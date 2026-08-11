import numpy as np
from os import urandom
from re import A, X
import random

debug = False
debugpermutation = False
b = 1600
r = 136 # r = 136 bytes
w = 64 # 1600 / 25 = 64
bytes_per_lane = 8 # 64 / 8 = 8
digest = 32 # digest = 32 bytes

R_CONS = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14]
]
R_CONS = np.array(R_CONS, dtype=np.uint8).reshape((1,5,5))
RC = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A,
    0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
    0x8000000080008081, 0x8000000000008009, 0x000000000000008A,
    0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
    0x000000000000800A, 0x800000008000000A, 0x8000000080008081,
    0x8000000000008080, 0x0000000080000001, 0x8000000080008008
]
'''
RC = [
    0x8000000000000000, 0x4101000000000000, 0x5101000000000001, 0x1000100000001, 
    0xd101000000000000, 0x8000000100000000, 0x8101000100000001, 0x9001000000000001, 
    0x5100000000000000, 0x1100000000000000, 0x9001000100000000, 0x5000000100000000,
    0xd101000100000000, 0xd100000000000001, 0x9101000000000001, 0xc001000000000001,
    0x4001000000000001, 0x100000000000001, 0x5001000000000000, 0x5000000100000001,
    0x8101000100000001, 0x101000000000001, 0x8000000100000000, 0x1001000100000001
]
'''
RC = np.array(RC, dtype=np.uint64)


def ror(x, l):
    return (x >> l) | (x << (w - l))

def theta(A):
    # A 形状：(n, 5, 5)
    C = A[:, :, 0] ^ A[:, :, 1] ^ A[:, :, 2] ^ A[:, :, 3] ^ A[:, :, 4]  # (n, 5)
    D = np.zeros_like(C)
    for x in range(5):
        D[:, x] = C[:, (x-1) % 5] ^ ror(C[:, (x+1) % 5], 1)
    return A ^ D[:, :, np.newaxis]  # 广播到 (n, 5, 5)


def rho(A):
    for i in range(5):
        for j in range(5):
            A[:, i, j] = ror(A[:, i, j], R_CONS[0, i, j])
    return A

def pi(A):
    B = np.zeros_like(A)
    for x in range(5):
        for y in range(5):
            B[:, y, (2*x + 3*y) % 5] = A[:, x, y]
    return B

def chi(A):
    B = A.copy()
    for x in range(5):
        B[:, x, :] = A[:, x, :] ^ ((~A[:, (x+1) % 5, :]) & A[:, (x+2) % 5, :])
    return B



def keccak_permutation(A, rounds):
    assert rounds <= 24
    if debugpermutation: printwords(A, "permutation input:")
    for i in range(rounds):
        A = theta(A)
        A = rho(A)
        A = pi(A)
        A = chi(A)
        A[:,0,0] ^= RC[i]
    return A
    
def to_binary(A):
    A_copy = A.copy()
    #binary_array = np.unpackbits(A_copy.astype(np.uint8)).reshape(-1, b)
    #binary_array = np.unpackbits(A_copy.view(np.uint8).reshape(-1, 8)[:, ::-1], axis=1).reshape(-1, 1600)
    binary_array = np.unpackbits(A_copy.view(np.uint8).reshape(-1, 8), axis=1).reshape(-1, 1600)
    return binary_array

def convert_to_binary(c0, c1):
    n = len(c0)
    cb0 = np.zeros((n, 1600), dtype=np.uint8)
    cb1 = np.zeros((n, 1600), dtype=np.uint8)
    byte_pos = 0
    for pos in range(0, 1600, 8):
        byte0 = c0[:, byte_pos].copy()
        byte1 = c1[:, byte_pos].copy()
        for k in range(pos + 7, pos - 1, -1):
            cb0[:, k] = byte0 & 1
            cb1[:, k] = byte1 & 1
            byte0 = byte0 >> 1
            byte1 = byte1 >> 1
        byte_pos += 1
    # cb0_tmp = np.zeros((n, 256), dtype=np.uint8)
    # cb1_tmp = np.zeros((n, 256), dtype=np.uint8)
    # for base in range(0, 256, 64):
    #     for i in range(64):
    #         cb0_tmp[:, base + i] = cb0[:, base + 63 - i]
    #         cb1_tmp[:, base + i] = cb1[:, base + 63 - i]
    return np.concatenate((cb0, cb1), axis=1)
# === data generation ===

def make_target_diff_samples(num, Nr, diff_type):
    p0 = np.frombuffer(urandom(200*num), dtype=np.uint64).copy().reshape(num,5,5)
    #print(p0)
    diff = np.zeros((num,5,5), dtype=np.uint64)
    diff[:,0,0] = 0x8000000000000000
    #diff[0,0,:] = 0x441326c0236cca84
    #print(diff[1,:,:])
    if diff_type == 1:
        p1 = p0^diff
    else:
        p1 = np.frombuffer(urandom(200*num), dtype=np.uint64).copy().reshape(num,5,5)

    c00 = keccak_permutation(p0, Nr-2)
    c01 = keccak_permutation(p0, Nr-1)
    c02 = keccak_permutation(p0, Nr)
    #T = np.zeros((num, 5), dtype=np.uint64)
    c10 = keccak_permutation(p1, Nr-2)
    c11 = keccak_permutation(p1, Nr-1)
    c12 = keccak_permutation(p1, Nr)
    c0 = c00 ^ c10
    c1 = c01 ^ c11
    c2 = c02 ^ c12
    '''
    c0 = keccak_permutation(A = p0, rounds=Nr)
    #T = np.zeros((num, 5), dtype=np.uint64)
    c1 = keccak_permutation(A = p1, rounds=Nr)
    c2 = c0^c1
    '''
    X = np.concatenate((to_binary(c0), to_binary(c1), to_binary(c2)), axis=1)
    print(X.shape)
    Y = np.full(num, diff_type, dtype=np.int32)
    return X, Y


def make_dataset(n, Nr):
    num = n // 2
    X_p, Y_p = make_target_diff_samples(num, Nr, diff_type=1)
    X_n, Y_n = make_target_diff_samples(n-num, Nr, diff_type=0)
    #Y_p = [1 for _ in range(num)]
    #Y_n = [0 for _ in range(num)]
    X = np.concatenate([X_p, X_n], axis=0)
    Y = np.concatenate([Y_p, Y_n], axis=0)
    # 打乱
    idx = np.random.permutation(n)
    return X[idx], Y[idx].reshape(-1, 1)
    '''
    X1 = np.concatenate((X_p, X_n), axis=0)
    print(X1.shape)
    Y0 = np.concatenate((Y_p, Y_n),axis=0)
    Y1 = Y0.reshape(-1,1)
    print(Y1.shape)
    X2 = np.append(X1,Y1,axis=1)
    np.random.shuffle(X2)
    X = X2[:,:3200]
    Y = X2[:,3200:]
    #print(Y)
    return X, Y
    '''

def make_dataset_diff(n, Nr):
    num = n // 2
    X_p = make_target_diff_samples_diff(num, Nr, diff_type=1)
    X_n = make_target_diff_samples_diff(num, Nr, diff_type=0)
    Y_p = [1 for _ in range(num)]
    Y_n = [0 for _ in range(num)]
    X1 = np.concatenate((X_p, X_n), axis=0)
    print(X1.shape)
    Y0 = np.concatenate((Y_p, Y_n),axis=0)
    Y1 = Y0.reshape(-1,1)
    print(Y1.shape)
    X2 = np.append(X1,Y1,axis=1)
    np.random.shuffle(X2)
    X = X2[:,:1600]
    Y = X2[:,1600:]
    #print(Y)
    return X, Y



def make_target_mc_diff_samples(num, Nr, s, diff_type):
    p0 = np.frombuffer(urandom(200*num*s), dtype=np.uint64).copy().reshape(num*s,5,5)
    #print(p0)
    diff = np.zeros((num*s,5,5), dtype=np.uint64)
    diff[:,0,0] = 0x8000000000000000
    #diff[0,0,:] = 0x441326c0236cca84
    #print(diff[1,:,:])
    if diff_type == 1:
        p1 = p0^diff
    else:
        p1 = np.frombuffer(urandom(200*num*s), dtype=np.uint64).copy().reshape(num*s,5,5)
    c0 = keccak_permutation(A = p0, rounds=Nr)
    #T = np.zeros((num, 5), dtype=np.uint64)
    c1 = keccak_permutation(A = p1, rounds=Nr)
    X = np.concatenate((to_binary(c0), to_binary(c1)), axis=1)
    print(X.shape)
    #print(X.shape)
    return X

def make_dataset_mc(n, Nr, s):
    num = n // 2
    X_p = make_target_mc_diff_samples(num, Nr, s, diff_type=1)
    X_p = X_p.reshape(num,3200*s)
    X_n = make_target_mc_diff_samples(num, Nr, s, diff_type=0)
    X_n = X_n.reshape(num,3200*s)
    Y_p = [1 for _ in range(num)]
    Y_n = [0 for _ in range(num)]
    X1 = np.concatenate((X_p, X_n), axis=0)
    print(X1.shape)
    Y0 = np.concatenate((Y_p, Y_n),axis=0)
    Y1 = Y0.reshape(-1,1)
    print(Y1.shape)
    X2 = np.append(X1,Y1,axis=1)
    np.random.shuffle(X2)
    X = X2[:,:3200*s]
    Y = X2[:,3200*s:]
    #print(Y)
    return X, Y



def extract_internal_diff_features_compact(state, num):
    """紧凑版本：只提取16位有效特征"""
    MASK_16 = 0xFFFF
    FEATURE_DIM = 3 * 5 * 5 * 16  # 1200
    X = np.zeros((num, FEATURE_DIM), dtype=np.uint8)

    for i in range(num):
        idx = 0
        for x in range(5):
            for y in range(5):
                lane = int(state[i, x, y])

                css0 = lane & MASK_16
                css1 = (lane >> 16) & MASK_16
                css2 = (lane >> 32) & MASK_16
                css3 = (lane >> 48) & MASK_16

                delta1 = css0 ^ css1
                delta2 = css0 ^ css2
                delta3 = css0 ^ css3

                # 只展开16位（不是64位）
                for z in range(16):
                    X[i, idx] = (delta1 >> z) & 1
                    X[i, idx + 1] = (delta2 >> z) & 1
                    X[i, idx + 2] = (delta3 >> z) & 1
                    idx += 3

    return X
def to_binary(state):
    """
    将 (num, 5, 5) uint64 状态转换为二进制特征
    输出: (num, 1600)
    """
    # state: (num, 5, 5) uint64
    # 每个uint64展开为64位
    # 总位数: num * 5 * 5 * 64 = num * 1600
    return np.unpackbits(state.view(np.uint8).reshape(-1, 25 * 8), axis=1)


def extract_hybrid_features(state, num):
    """
    混合特征提取: 紧凑差分 + 原始密文
    输出: (num, 2800)
    """
    # 1. 紧凑差分特征 (1200维)
    diff_features = extract_internal_diff_features_compact(state, num)

    # 2. 原始密文特征 (1600维)
    raw_features = to_binary(state)

    # 3. 拼接
    X = np.concatenate([diff_features, raw_features], axis=1)

    return X

def extract_internal_diff_features_vectorized(state, num):
    """
    从Keccak状态中提取内部差分特征 - 混合向量化版本
    """
    MASK_16 = 0xFFFF
    FEATURE_DIM = 3 * 5 * 5 * 64
    X = np.zeros((num, FEATURE_DIM), dtype=np.uint8)

    # 使用 view 将 uint64 拆分为 4 个 uint16
    # 但需要小心字节序，这里使用位运算更安全
    for i in range(num):
        idx = 0
        for x in range(5):
            for y in range(5):
                lane = int(state[i, x, y])  # 转换为 Python int

                # 提取4个CSS
                css0 = lane & MASK_16
                css1 = (lane >> 16) & MASK_16
                css2 = (lane >> 32) & MASK_16
                css3 = (lane >> 48) & MASK_16

                # 计算delta
                delta1 = css0 ^ css1
                delta2 = css0 ^ css2
                delta3 = css0 ^ css3

                # 展开位
                for z in range(16):
                    X[i, idx] = (delta1 >> z) & 1
                    X[i, idx + 1] = (delta2 >> z) & 1
                    X[i, idx + 2] = (delta3 >> z) & 1
                    idx += 3

    return X



def make_internal_diff_samples(num, Nr, diff_type, diff_weight=1, target_css=2):
    """
    生成内部差分样本 - 向量化版本
    """
    # 1. 生成随机状态 (num, 5, 5)
    p = np.frombuffer(urandom(200 * num), dtype=np.uint64).copy().reshape(num, 5, 5)

    if diff_type == 1:
        # 2. 构造对称状态 (向量化)
        # 使用 view 将 uint64 转换为 uint16 进行处理
        # 注意: 需要处理字节序问题
        MASK_16 = np.uint64(0xFFFF)
        base = p & MASK_16
        p_sym = base | (base << 16) | (base << 32) | (base << 48)

        # 3. 施加内部差分
        css_ranges = {
            0: (0, 16),
            1: (16, 32),
            2: (32, 48),
            3: (48, 64)
        }
        start, end = css_ranges[target_css]

        diff = np.zeros((num, 5, 5), dtype=np.uint64)
        for i in range(num):
            # 关键：所有差分在同一个 lane 中
            x = np.random.randint(0, 5)
            y = np.random.randint(0, 5)
            positions = set()
            while len(positions) < diff_weight:
                bit = np.random.randint(start, end)
                if bit not in positions:
                    positions.add(bit)
                    diff[i, x, y] |= np.uint64(1 << bit)

        p = p_sym ^ diff
        '''
        # 生成所有随机位置 (批量)
        for i in range(num):
            for _ in range(diff_weight):
                x = np.random.randint(0, 5)
                y = np.random.randint(0, 5)
                bit = np.random.randint(start, end)
                # 使用 Python int 计算后赋值
                diff[i, x, y] = diff[i, x, y] | np.uint64(1 << bit)

        p = p_sym ^ diff
        '''
    # 4. 应用Keccak置换
    c = keccak_permutation(A=p, rounds=Nr)

    # 5. 提取内部差分特征
    #X = extract_internal_diff_features_vectorized(c, num)
    #X =extract_internal_diff_features_compact(c, num)
    X = extract_hybrid_features(c, num)
    Y = np.full(num, diff_type, dtype=np.int32)
    return X, Y




def make_internal_diff_dataset(n, Nr, diff_weight=1, target_css=2):
    """
    内部差分数据集构造函数
    """
    num = n // 2

    X_p, Y_p = make_internal_diff_samples(num, Nr, diff_type=1,
                                          diff_weight=diff_weight,
                                          target_css=target_css)
    X_n, Y_n = make_internal_diff_samples(n - num, Nr, diff_type=0)

    X = np.concatenate([X_p, X_n], axis=0)
    Y = np.concatenate([Y_p, Y_n], axis=0)

    idx = np.random.permutation(n)
    return X[idx], Y[idx].reshape(-1, 1)


# 固定参数
FIXED_X = 0
FIXED_Y = 0
FIXED_CSS = 2  # CSS2
FIXED_BIT = 32  # 在CSS2内的bit位置 (32-47)


def make_internal_diff_samples_fixed(num, Nr, diff_type,
                                     diff_weight=1,
                                     fixed_lane=(0, 0),
                                     fixed_css=2,
                                     fixed_bits=[0]):
    """
    固定 diff 位置的数据集生成
    """
    p = np.frombuffer(urandom(200 * num), dtype=np.uint64).copy().reshape(num, 5, 5)

    if diff_type == 1:
        # 构造对称状态
        MASK_16 = np.uint64(0xFFFF)
        base = p & MASK_16
        p_sym = base | (base << 16) | (base << 32) | (base << 48)

        # 固定 diff
        diff = np.zeros((num, 5, 5), dtype=np.uint64)

        x, y = fixed_lane
        css_ranges = {0: (0, 16), 1: (16, 32), 2: (32, 48), 3: (48, 64)}
        start, end = css_ranges[fixed_css]

        # 使用 Python int 计算，最后转换为 np.uint64
        fixed_diff_value = 0  # Python int
        for bit in fixed_bits:
            fixed_diff_value |= (1 << (start + bit))  # Python int 运算

        # 转换为 np.uint64 并应用到所有样本
        diff[:, x, y] = np.uint64(fixed_diff_value)

        p = p_sym ^ diff

    c = keccak_permutation(A=p, rounds=Nr)
    #X = extract_internal_diff_features_compact(c, num)
    X = extract_hybrid_features(c, num)
    Y = np.full(num, diff_type, dtype=np.int32)
    return X, Y


def make_fixed_diff_dataset(n, Nr, diff_weight=1,
                            fixed_lane=(0, 0),
                            fixed_css=2,
                            fixed_bits=[0]):
    """
    固定 diff 数据集构造函数
    """
    num = n // 2

    X_p, Y_p = make_internal_diff_samples_fixed(
        num, Nr, diff_type=1,
        diff_weight=diff_weight,
        fixed_lane=fixed_lane,
        fixed_css=fixed_css,
        fixed_bits=fixed_bits
    )

    X_n, Y_n = make_internal_diff_samples_fixed(
        n - num, Nr, diff_type=0
    )

    X = np.concatenate([X_p, X_n], axis=0)
    Y = np.concatenate([Y_p, Y_n], axis=0)

    idx = np.random.permutation(n)
    return X[idx], Y[idx].reshape(-1, 1)



