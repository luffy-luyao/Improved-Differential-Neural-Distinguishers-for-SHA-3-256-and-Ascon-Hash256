import numpy as np
import pandas as pd
from os import urandom
from time import time
debug = False
debugpermutation = False

def ascon_permutation(State, rounds,t):
    """
    Ascon core permutation for the sponge construction - internal helper function.
    S: Ascon state, a list of 5 64-bit integers
    rounds: number of rounds to perform
    returns nothing, updates S
    """
    S = State.copy()
    assert rounds <= 12
    if debugpermutation: printwords(S, "permutation input:")
    for r in range(12-rounds, 12):
        # --- add round constants ---
        S[:,2] ^= (0xf0 - r*0x10 + r*0x1)
        if debugpermutation: printwords(S, "round constant addition:")
        # --- substitution layer ---
        S[:,0] ^= S[:,4]
        S[:,4] ^= S[:,3]
        S[:,2] ^= S[:,1]
        t[:, 0] = S[:, 0]
        t[:, 1] = S[:, 1]
        t[:, 2] = S[:, 2]
        t[:, 3] = S[:, 3]
        t[:, 4] = S[:, 4]
        t[:, 0] = ~t[:, 0]
        t[:, 1] = ~t[:, 1]
        t[:, 2] = ~t[:, 2]
        t[:, 3] = ~t[:, 3]
        t[:, 4] = ~t[:, 4]
        t[:, 0] &= S[:, 1]
        t[:, 1] &= S[:, 2]
        t[:, 2] &= S[:, 3]
        t[:, 3] &= S[:, 4]
        t[:, 4] &= S[:, 0]
        S[:, 0] ^= t[:, 1]
        S[:, 1] ^= t[:, 2]
        S[:, 2] ^= t[:, 3]
        S[:, 3] ^= t[:, 4]
        S[:, 4] ^= t[:, 0]
        S[:,1] ^= S[:,0]
        S[:,0] ^= S[:,4]
        S[:,3] ^= S[:,2]
        S[:,2] =  ~S[:,2]
        if debugpermutation: printwords(S, "substitution layer:")
        # --- linear diffusion layer ---
        S[:,0] ^= rotr(S[:,0], 19) ^ rotr(S[:,0], 28)
        S[:,1] ^= rotr(S[:,1], 61) ^ rotr(S[:,1], 39)
        S[:,2] ^= rotr(S[:,2],  1) ^ rotr(S[:,2],  6)
        S[:,3] ^= rotr(S[:,3], 10) ^ rotr(S[:,3], 17)
        S[:,4] ^= rotr(S[:,4],  7) ^ rotr(S[:,4], 41)
        if debugpermutation: printwords(S, "linear diffusion layer:")
    return S
# === helper functions ===

def get_random_bytes(num):
    import os
    return to_bytes(os.urandom(num))

def zero_bytes(n):
    return n * b"\x00"

def ff_bytes(n):
    return n * b"\xFF"

def to_bytes(l): # where l is a list or bytearray or bytes
    return bytes(bytearray(l))

def bytes_to_int(bytes):
    return sum([bi << (i*8) for i, bi in enumerate(to_bytes(bytes))])

def bytes_to_state(bytes):
    return [bytes_to_int(bytes[8*w:8*(w+1)]) for w in range(5)]

def int_to_bytes(integer, nbytes):
    return to_bytes([(integer >> (i * 8)) % 256 for i in range(nbytes)])

def rotr(val, r):
    return (val >> r) | ((val & (1<<r)-1) << (64-r))

def bytes_to_hex(b):
    return b.hex()
    #return "".join(x.encode('hex') for x in b)

def printstate(S, description=""):
    print(" " + description)
    print(" ".join(["{s:016x}".format(s=s) for s in S]))

def printwords(S, description=""):
    print(" " + description)
    print("\n".join(["  x{i}={s:016x}".format(**locals()) for i, s in enumerate(S)]))


def to_binary(S):
    binary_array = np.unpackbits(S.view(np.uint8).reshape(-1, 8)[:, ::-1], axis=1).reshape(-1, 320)
    return binary_array

# === data generation ===

def make_target_diff_samples(num, Nr, diff_type):
    p0 = np.frombuffer(urandom(40*num), dtype=np.uint64).copy().reshape(num, 5)
    #p0 = np.random.randint(0, 2 ** 64, size=(num, 5), dtype=np.uint64)
    #print(p0)
    # diff = np.zeros(5, dtype=np.uint64)
    # diff[np.arange(0, 5, 5)] = 1
    diff = np.zeros((num, 5), dtype=np.uint64)
    diff[:,0] = 0x0000000000000001
    #print(diff[0,:])
    if diff_type == 1:
        p1 = p0^diff
    else:
        p1 = np.frombuffer(urandom(40*num), dtype=np.uint64).copy().reshape(num, 5)
        #p1 = np.random.randint(0, 2 ** 64, size=(num, 5), dtype=np.uint64)
    #p1 = p1.astype(np.uint64)
    T = np.zeros((num, 5), dtype=np.uint64)

    c00 = ascon_permutation(State = p0, rounds=Nr-2,t=T)
    c01 = ascon_permutation(State = p0, rounds=Nr-1,t=T)
    c02 = ascon_permutation(State = p0, rounds=Nr,t=T)
    #T = np.zeros((num, 5), dtype=np.uint64)
    c10 = ascon_permutation(State = p1, rounds=Nr-2,t=T)
    c11 = ascon_permutation(State = p1, rounds=Nr-1,t=T)
    c12 = ascon_permutation(State = p1, rounds=Nr,t=T)
    c0 = c00 ^ c10
    c1 = c01 ^ c11
    c2 = c02 ^ c12
    '''
    c0 = ascon_permutation(State = p0, rounds=Nr,t=T)
    c1 = ascon_permutation(State = p1, rounds=Nr,t=T)
    c2 = c0^c1
    '''
    X = np.concatenate([to_binary(c0), to_binary(c1), to_binary(c2)], axis=1)
    #print(X.shape)
    return X
def make_target_mc_diff_samples(num, Nr, s, diff_type):
    p0 = np.frombuffer(urandom(40*num*s), dtype=np.uint64).copy().reshape(num*s,5)
    #print(p0)
    diff = np.zeros((num*s,5), dtype=np.uint64)
    diff[:,0] = 0x0000000000000001
    #diff[0,0,:] = 0x441326c0236cca84
    #print(diff[1,:,:])
    if diff_type == 1:
        p1 = p0^diff
    else:
        p1 = np.frombuffer(urandom(40*num*s), dtype=np.uint64).copy().reshape(num*s,5)
    T = np.zeros((num*s, 5), dtype=np.uint64)

    c00 = ascon_permutation(State = p0, rounds=Nr-2,t=T)
    c01 = ascon_permutation(State = p0, rounds=Nr-1,t=T)
    c02 = ascon_permutation(State = p0, rounds=Nr,t=T)
    #T = np.zeros((num, 5), dtype=np.uint64)
    c10 = ascon_permutation(State = p1, rounds=Nr-2,t=T)
    c11 = ascon_permutation(State = p1, rounds=Nr-1,t=T)
    c12 = ascon_permutation(State = p1, rounds=Nr,t=T)
    c0 = c00 ^ c10
    c1 = c01 ^ c11
    c2 = c02 ^ c12
    '''
    c0 = ascon_permutation(State = p0, rounds=Nr,t=T)
    c1 = ascon_permutation(State = p1, rounds=Nr,t=T)
    c2 = c0^c1
    '''
    X = np.concatenate([to_binary(c0), to_binary(c1), to_binary(c2)], axis=1)
    print(X.shape)
    #print(X.shape)
    return X

def make_dataset(n, Nr):
    t0=time()
    num = n // 2
    X_p = make_target_diff_samples(num, Nr, diff_type=1)
    X_n = make_target_diff_samples(num, Nr, diff_type=0)
    t1 = time()
    t = (t1 - t0)
    Y_p = [1 for _ in range(num)]
    Y_n = [0 for _ in range(num)]
    X1 = np.concatenate((X_p, X_n), axis=0)
    #print(X1.shape)
    Y0 = np.concatenate((Y_p, Y_n),axis=0)
    Y1 = Y0.reshape(-1,1)
    #print(Y1.shape)
    X2 = np.append(X1,Y1,axis=1)
    np.random.shuffle(X2)
    X = X2[:,:960]
    Y = X2[:,960:]
    #print("生成数据所需时间"+str(t)+"s")
    return X, Y
    #return X2




def make_dataset_mc(n, Nr, s):
    num = n // 2
    X_p = make_target_mc_diff_samples(num, Nr, s, diff_type=1)
    X_p = X_p.reshape(num,960*s)
    X_n = make_target_mc_diff_samples(num, Nr, s, diff_type=0)
    X_n = X_n.reshape(num,960*s)
    Y_p = [1 for _ in range(num)]
    Y_n = [0 for _ in range(num)]
    X1 = np.concatenate((X_p, X_n), axis=0)
    print(X1.shape)
    Y0 = np.concatenate((Y_p, Y_n),axis=0)
    Y1 = Y0.reshape(-1,1)
    print(Y1.shape)
    X2 = np.append(X1,Y1,axis=1)
    np.random.shuffle(X2)
    X = X2[:,:960*s]
    Y = X2[:,960*s:]
    #print(Y)
    return X, Y
def save_dataset_csv(X, Y, filename='simulated_dataset.csv'):
    """
    将数据集保存为 CSV 格式
    X: 特征数据，shape (n_samples, 640)
    Y: 标签数据，shape (n_samples, 1)
    """
    # 将 X 和 Y 合并成一个 DataFrame
    # 特征列命名为 feature_0 到 feature_639
    feature_cols = [f'feature_{i}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_cols)
    # 添加标签列
    df['label'] = Y.flatten()  # flatten 将 (n,1) 变为 (n,)
    
    # 保存为 CSV
    df.to_csv(filename, index=False)
    print(f"数据集已保存至 {filename}")



if __name__ == '__main__':
    for i in range(4,5,1):
        X, Y = make_dataset(n=10 ** 4, Nr=i)
        save_dataset_csv(X, Y, 'asconpermutation_simulated_data.csv')

    


