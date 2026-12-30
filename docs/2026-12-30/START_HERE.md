# PrismQuant 实验指令｜用 1 bit 编码两条推理路径

**请直接执行本文件。它替代上版 Split 实验指令。** 只做下面这一条主线。先在 M1 的 PrismQuant C0 上完成一次校准和一次独立验证。复用现有 W4A4KV4、R1、采样器和判分器。每个生成位置只做一次原模型前向。只读取原生 INT4 整数码和本来就会计算的下一词概率。保持模型、精度、权重、缓存和计算图不变，不训练，不调用第二个模型，不增加逐层回放。新建独立目录，其他实验照常。

**要回答的问题**　能否用激活码流的可压缩性，决定如何将同一个模型的推理分布分成两半，从而在固定采样次数下覆盖更多可解的题？首要检验是 INT4 码流能否比输出熵和普通调温多提供有用信息。

## 1　一个可以直接优化的信息论目标

每道题单独考虑。令 P 为普通 C0 的完整轨迹分布，$Y\in\{0,1\}$ 表示在指定预算内正常结束且答对。编码器将轨迹分为两个等概率描述，标记为 $Z=\pm1$。部署时各独立抽一条。定义 $p=P(Y=1)$ 和 $p_\pm=P(Y=1\mid Z=\pm1)$。若 $P=(P_++P_-)/2$，则

$$\boxed{\Delta\mathrm{Pass@2}=\tfrac14(p_+-p_-)^2
=(\mathbb E[YZ])^2=p(1-p)\,I_{\chi^2}(Y;Z).}$$

这里 $I_{\chi^2}=\chi^2(P_{YZ}\Vert P_Y P_Z)$，使用 Pearson 散度。最后一式由二元联合表直接展开，p 为 0 或 1 时增益取零。这个恒等式对每道题、每个固定预算分别成立。请先在题内求量再跨题平均。两道题的有利方向可以相反。

**研究目标**　把有限的 1 bit 用于区分同题上成功率不同的轨迹。两路平均的单路准确率和完整生成长度分布保持原值。任意文本差异、词汇熵、隐状态距离都不能代替上述目标。若 $p_+=p_-$，理论增益就是零。

## 2　怎样从原始 INT4 码流读取信息

在 M1 第 14 层（从 0 开始）的 gate/up 共享入口，读取真实 A4 整数码 $k_{t,i}\in\{0,\ldots,15\}$。逐行维护 16×16 的整数计数表 N，初始全零。对当前时刻，从前一个输入位置到当前位置，统计所有通道的码转移 $C_t(a,b)$。用 Krichevsky–Trofimov 半计数预测分配得到比特数

$$L_t=-\frac1d\sum_{a,b} C_t(a,b)\log_2
\frac{N(a,b)+1/2}{\sum_jN(a,j)+8}.$$

先算长度再令 $N\gets N+C_t$。这是按历史估计的冻结概率对一帧编码的理想码长，单位为 bit/通道，无需存储实际比特流。最后一个真实 prompt token 只作初始前码，之后逐生成位置更新。忽略 padding，每个样本自己的 N、前码和滑窗随 batch 压缩同步移动。两个投影共享输入时只统计一次。只做到选中编码位置或超过窗口为止。

**编码位置**　t 表示已生成的 token 数。在 $64\le t\le1023$ 内，首次遇到下一词最大概率不超过 0.75 的位置，就用掉这一 bit。概率取仓库实际 temperature、top-k、top-p 后归一化的结果。此位置是抽取下一个 token 之前可判定的停时。若没有命中，两路保持原始 C0。固定触发规则，所有对照相同。

**编码上下文**　$c=\mathbf1[L_t>\mathrm{median}(L_{t-32:t-1})]$。其含义是当前位置的 INT4 码流比最近的历史更难编码还是更容易编码。上下文只选择码表，不直接指定正负分支。这个码长是否与解题有关是需要检验的假设。

## 3　一次算术编码式分配，保持整条路径分布

选中位置，将合法 token 按概率降序、同概率按 token ID 升序排列。各 token 在累计概率轴 $[0,1)$ 上占区间 $I_a$，长度为 $p_a$。把概率轴等分为 8 个区间 $B_j$。对每个上下文 c 选一个 8 位符号码字 $\theta_c$，恰好四个 +1、四个 −1。对分支 $s=\pm1$：

$$p_s(a\mid h)=2\sum_{j:\theta_{c,j}=s}|I_a\cap B_j|.$$

每路质量恰好为 1，平均值逐 token 等于原始 p。跨边界的大概率 token 必须按区间重叠长度拆开，不能整词分箱。等价的快速实现是均匀选择本路的四个子区间之一，再在该区间均匀采一个 U，交给原采样器的逆 CDF。只改变这一个位置的 U，随后全部恢复普通采样。每条完整轨迹至多一次，禁止每一步重置分支概率。

两路从相同的固定 prompt 启动，独立随机流，可以各自在不同的历史上命中。允许共享固定 prompt 缓存，不允许复制已经随机生成的一段前缀再套用独立性结论。触发前两路条件概率完全一致，触发后对给定轨迹仅一个条件因子不同，故完整轨迹也满足概率守恒。可表示为

$$P_s(\tau)=P(\tau)(1+s\,z(\tau)^\top\theta),\qquad \mathbb E_P[z]=0.$$

其中 $\theta$ 为拼接的 16 维向量。z 仅在命中的 c 对应八维有值，取 $z_{c,j}=|I_a\cap B_j|/p_a-1/8$，a 为该步实际采到的 token。未命中令 z 为零。这个表示有两个好处。单条轨迹的似然比在 [0,2] 内，而且不用为每一个码本分别跑 GPU。

## 4　从普通 C0 轨迹直接解出最优码本

先生成独立的普通 C0 轨迹，首次触发时保存 z、c、触发位置、熵和码长。每道题 K=4 条独立样本。令 $v_i=(Y_i-1/2)z_i$。每道题的矩阵为

$$M_x=\frac{(\sum_i v_i)(\sum_i v_i)^\top-\sum_i v_i v_i^\top}{K(K-1)}.$$

对任何预先固定的码本，$\theta^\top M_x\theta$ 是该题 Pass@2 增益的无偏估计。减 1/2 是常数控制变量，减去自乘项是为了消除抽样噪声。不要把负估计截成零。每个上下文有 $\binom84=70$ 个平衡码字，两路整体交换不改变目标，所以只需穷举 $70^2/2=2450$ 个码本：

$$\boxed{\theta^*=\arg\max_{\theta}\theta^\top\left(\frac1n\sum_xM_x\right)\theta.}$$

这给出指定码族内经验目标的精确最大值。构造集最大值有选优偏差，必须冻结后在新题上报告。输入统计仅需 16 维，附录已有 CPU 代码。

**首答也能离线评估。** 令 $R_{ij}$ 是两条轨迹中最早正常结束者的正确标记，同长度取平均，都超时算 0。对称性使一次项消失。相对普通双采样的首答增益估计矩阵为

$$F_x=-\frac{\sum_{i\ne j}(R_{ij}-1/2)z_i z_j^\top}{K(K-1)}.$$

主方法只按 M 选码，用相同冻结码本报告 F。理论保证只覆盖至少一路答对。若 F 不升，不能将覆盖增益说成最终答案准确率提高。

## 5　执行顺序与最强对照

1. **工程核对。** 参考 [仓库的采样器](https://github.com/ForeverBlue816/PrismQuant-reasoning-W4A4KV4/blob/3839a4f/scripts/rq_common.py) 和 [实际 A4 网格](https://github.com/ForeverBlue816/PrismQuant-reasoning-W4A4KV4/blob/3839a4f/scripts/cf_core.py)。先在 4 题核对捕获真实码、前向次数、流式统计、触发位置、质量守恒和动态缩批。只记录统计且未干预时，采样结果必须复现。只有文本的旧轨迹无法恢复 z。
2. **调温与定集。** 在单独 32 题上从 0.60、0.75、0.85 中冻结最强同温和一冷一热基线。另取 64 题构造、128 题筛选，题源和难度分层，去除训练、旧校准、MATH-500、AIME-120 及其他划分中的重复或近重复。每路 16,384 新 token，两路合计不超过 32,768。128 题只用于方法筛选。
3. **先复用轨迹。** 构造集和筛选集都在锁定同温下每题生成 4 条 C0。每个采样目录独立，随机流包含题号和复本号。嵌套在同一批轨迹上比较四种编码。主方法用 INT4 码长 c。最强对照用输出熵相对过去 32 步中位数的高低替代 c，保持相同触发、相同码本容量、相同求解器。再加不区分上下文的 35 个码本，以及用预冻结的随机二值上下文训练 2450 个码本。所有算法只用构造集选码。输出筛选集题级配对区间和删一题稳定性。另用题内打乱 Y 并重新选码校验选优噪声。不能打乱后只复用已选的赢家。
4. **有独立信号才做新双路生成。** 用新问题和独立随机流比较同温 IID、强异温组合、熵编码和 INT4 编码。各路生成到自然结束或预算上限，以便同时测覆盖和首答。按题 bootstrap，记录触发率、$\mathrm{Pass@2}$、首答正确率、完整总 token、首答轮数、实际 GPU 秒和峰值显存。最高同温基线有理论保证，一冷一热组合必须实测。若码流特征不优于等容量熵对照，停止把它当成量化特有贡献。若只有覆盖改善，优先验证有外部检查器的任务。
5. **只交一份决策报告。** 回答 INT4 码长相对输出熵是否有独立信息，离线收益是否在实际两路中复现，首答或合法验证器能否兑现收益，以及时间成本是否值得。不得把题内样本对当作独立问题。首轮不发布新模型，不重做权重量化。

## 附录　可直接提取为 bitcode.py 的 NumPy 参考实现

下列代码只负责统计、求解、离线估计和概率分配。GPU 的真实码捕获与采样器接入需在仓库中实现。自测使用合成概率，未运行真实模型。

```python
import numpy as np
from itertools import combinations

# KV and activations stay on device in production. This NumPy version checks the math.
def kt_length(hist, previous, current):
    """hist: 16x16 counts from earlier steps of this one row, initially zeros."""
    old = np.asarray(previous, dtype=int).ravel()
    new = np.asarray(current, dtype=int).ravel()
    assert old.shape == new.shape and old.size and hist.shape == (16,16)
    assert min(old.min(),new.min()) >= 0 and max(old.max(),new.max()) < 16
    counts = np.bincount(16*old+new, minlength=256).reshape(16,16)
    prob = (hist+0.5)/(hist.sum(axis=1, keepdims=True)+8.)
    length = -(counts*np.log2(prob)).sum()/old.size
    hist += counts
    return length

def book():
    # Fix the global sign; changing both signs only swaps the two paths.
    W = -np.ones((70,8))
    for i,J in enumerate(combinations(range(8),4)):
        W[i,list(J)] = 1.
    return np.array([np.r_[a,b] for a in W if a[0]==1 for b in W])

def atoms(p):
    """p sorted decreasingly, ties in token-id order. A[a,j] is interval overlap."""
    p=np.asarray(p,float)
    assert p.ndim==1 and p.size and (p>=0).all() and abs(p.sum()-1)<1e-6
    edges=np.r_[0.,np.cumsum(p/p.sum())]
    edges[-1]=1.
    u=np.arange(9)/8
    return np.maximum(0.,np.minimum(edges[1:,None],u[None,1:])-
                         np.maximum(edges[:-1,None],u[None,:-1]))

def feature(A,c,index):
    v=np.zeros(16)
    assert c in (0,1) and A[index].sum()>0
    v[c*8:c*8+8]=A[index]/A[index].sum()-1./8
    return v

def sample_law(A,c,code,branch):
    s=code[8*c:8*c+8]
    assert np.all(np.abs(s)==1) and s.sum()==0 and branch in (-1,1)
    return A@(1+branch*s)

def moments(Z,Y,L,center=.5):
    # Z[question,replicate,16]. Y is already zero on truncation or late failure.
    # L is time to natural completion or +inf if no valid termination in budget.
    Z,Y,L=np.asarray(Z,float),np.asarray(Y,float),np.asarray(L,float)
    n,k,d=Z.shape
    assert k>=2 and (n,k)==Y.shape==L.shape and d==16
    assert np.all((Y==0)|(Y==1)) and np.all(np.isfinite(L)|(Y==0))
    V=Z*(Y-center)[...,None]
    S=V.sum(axis=1)
    M=(np.einsum('ni,nj->nij',S,S)-np.einsum('nki,nkj->nij',V,V))/(k*(k-1))
    # Symmetric first-finish payoff. Ties broken by a fair coin.
    x,y=L[:,:,None],L[:,None,:]
    a,b=Y[:,:,None],Y[:,None,:]
    R=np.where(x<y,a,np.where(x>y,b,.5*(a+b)))
    R=(R-center)*(1-np.eye(k))
    F=-np.einsum('nki,nkl,nlj->nij',Z,R,Z)/(k*(k-1))
    return M,F

def choose(M):
    C=book()
    scores=np.einsum('bi,ij,bj->b',C,M.mean(0),C)
    return C[np.argmax(scores)].copy()

def evaluate(C,M):
    return np.einsum('i,nij,j->n',C,M,C)

if __name__=='__main__':
    C=book()
    assert C.shape==(2450,16)
    p=np.array([.43,.26,.20,.08,.03])
    A=atoms(p)
    z=np.stack([feature(A,1,i) for i in range(len(p))])
    assert np.allclose(p@z,0)
    for branch in (-1,1):
        mass=p[None,:]*(1+branch*(C@z.T))
        assert np.allclose(mass.sum(1),1) and mass.min()>-1.e-12
        assert np.allclose(mass[0],sample_law(A,1,C[0],branch))
    # Enumerate every ordered pair, not a random sample.
    I,J=np.indices((5,5)); ij=np.array([I.ravel(),J.ravel()]).T
    prob=p[ij].prod(1)
    success=np.array([0.,1.,1.,0.,0.])
    times=np.array([1.,2.,3.,4.,np.inf])
    M,F=moments(z[ij],success[ij],times[ij])
    plus=sample_law(A,1,C[0],1); minus=sample_law(A,1,C[0],-1)
    first=np.where(times[:,None]<times,success[:,None],
            np.where(times[:,None]>times,success,.5*(success[:,None]+success)))
    exact=((np.outer(plus,minus)-np.outer(p,p))*first).sum()
    assert np.isclose(prob@evaluate(C[0],F),exact)
    assert np.isclose(prob@evaluate(C[0],M),((plus-minus)@success/2)**2)
    best=choose(M*prob[:,None,None])
    assert np.isclose(prob@evaluate(best,M),np.max(((C@(z.T@(p*success)))**2)))
    hist=np.zeros((16,16),dtype=np.int64)
    assert kt_length(hist,[1,2],[3,4])==4.
    print('OK: 2450 codes, exact distribution, Pass@2 and first-finish identities')
```

## 参考

编码依据包括 [Witten、Neal 与 Cleary 的算术编码](https://web.stanford.edu/class/ee398a/handouts/papers/WittenACM87ArithmCoding.pdf)、[通用编码与 KT 概率分配](https://people.lids.mit.edu/yp/homepage/data/itbook-export.pdf) 以及 [二元依赖与主惯性分量](https://arxiv.org/abs/1704.00820)。已有 [SimpleStrat](https://papers.neurips.cc/paper_files/paper/2025/file/a99cbe298888dc87029faa80eb10d2b9-Paper-Conference.pdf) 和 [Learning Stratified Policies](https://arxiv.org/abs/2611.23154) 研究分层生成。本文提出的码流上下文、受限码本与离线优化组合仍需实验和查新验证。
