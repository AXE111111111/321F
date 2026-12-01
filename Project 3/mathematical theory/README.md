[README(1).md](https://github.com/user-attachments/files/35651263/README.1.md)
# MTH321 Project 3 · Topic 2｜用一维 wave model 能解释 2011 Tohoku tsunami 的到时吗？

## 1 研究问题与判定标准

2011 年 3 月 11 日，Tohoku 地震在深海 DART 记录中留下了可辨认的水位异常。本研究选取 DART 21418，检验以测站水深估算的 constant-depth wave speed 能否在 ±3 min 内解释该站首次持续正向异常的到时。

| 原题 | 本研究的回答 |
|---|---|
| 1. 哪个实际判断由谁使用？ | 分析深海记录时，用已观测的到时判断单一波速与震中距离是否足够解释首次持续水位上升，以及是否需要引入沿程水深或有限震源。 |
| 2. Principal question 是什么？ | 把 DART 21418 的水深作为独立给定的路径水深，能否在 ±3 min 内解释该站记录中第一次持续正向水位异常的时刻？该问题可以在选择算法之前提出。 |
| 3. 测到了什么，缺少什么？ | NOAA 提供 UTC 时间、bottom-pressure 换算的水柱高度、fitted tide、residual、站点坐标和站点水深。事件记录给出震中和 origin time。沿程 bathymetry、有限震源的起动位置与时刻、源波形及每个早期异常的成因未由这一条站点序列唯一给出。 |
| 4. 最简单可辩护的 IBVP 是什么？ | 沿一条理想路径传播的 1D linear shallow-water wave，constant depth，右行紧支撑 pulse，远端边界。忽略二维折射、变深、复杂破裂、海岸反射及耗散。下文明确给出全部初边值。 |
| 5. 什么量可以区分两种结论？ | Quantity of interest 为模型与观测的 sustained-threshold arrival time 之差。绝对值不超过 180 s 时，模型达到本例的解释精度。180 s 相当于到时段的三个采样间隔，是本例选定的研究容差。 |
| 6. 怎样推翻结论？ | 保持 detector 与原始数据固定即可复查 residual。若改用合理采样或 source 定义就跨过容差，应降低结论强度。若 grid refinement 使模型 arrival 改变数分钟，则必须先解决数值误差，再讨论物理模型。 |
| 7. 三周内可行吗，有何 fallback？ | Week 11 完成数据处理、两种更新式与精确解测试。Week 12 做 refinement、稳定性与敏感性分析。Week 13 完成独立复算、图表与答辩。Fallback 是只保留一个站、一个独立水深和同一 detector，完成两种 scheme、stress test、分离 refinement、fidelity 和 matched cost。 |

## 2 观测数据、到时定义与路径

### 2.1 Source record 与 receiving station

NOAA 事件页给出震中 $(38.322^{\circ}\mathrm{N}, 142.369^{\circ}\mathrm{E})$ 与测站 $(38.718^{\circ}\mathrm{N}, 148.698^{\circ}\mathrm{E})$ 的坐标。以地震 origin time 05:46:23 UTC 作为模型的 source time，记作 $t_s$。

记文件第 10 列的第 $i$ 个 residual 为 $r_i$，单位为 m water column。该列已减去 fitted tide。在 05:00–05:45 UTC 左闭右开区间计算 median，得 $r_{\mathrm{base}}=-0.01603\ \mathrm{m}$。用于检测的观测量为

$$
y_i = r_i - r_{\mathrm{base}}.
$$

地震发生后不久，05:49:30 至 05:50:00 的原 residual 先后为 −0.34631、+0.81869、−0.96497 m。从震源时刻开始取绝对值首次越阈，会选中这段快速交替的异常。单站记录不足以确定其物理来源。

### 2.2 Arrival detector

本例研究其后的 sustained positive arrival。分析窗为 **06:00–06:40 UTC**，两端均包含，窗内每 60 s 一条，无缺样。设 threshold 为 $y_{\mathrm{th}} = 0.10\ \mathrm{m}$。取首对时间相隔 60 s 且分别满足 $y_i \geq y_{\mathrm{th}}$ 与 $y_{i+1} \geq y_{\mathrm{th}}$ 的样本。用第一个样本的 UTC 时刻作为 arrival，由第二个样本确认。缺样会打断连续性。这个窗口与正向判据都是回顾性的定义，可能忽略更早或负向的真实信号。

| UTC | 原 residual (m) | $y_i$ (m) | 判读 |
|---|---:|---:|---|
| 06:13 | 0.09420 | 0.11023 | 单点越阈 |
| 06:14 | −0.00742 | 0.00861 | 连续性中断 |
| 06:15 | 0.21762 | 0.23365 | 第一个被确认的越阈样本 |
| 06:16 | 0.36065 | 0.37668 | 确认 06:15 到时 |

取 06:15:00 UTC 减去 05:46:23 UTC，得到 observed travel time $T_{\mathrm{obs}} = 1717\ \mathrm{s}$，即 **28 min 37 s**。这是按采样记录检出的时刻。连续信号开始偏离背景的时间仍有不确定性。

### 2.3 Great-circle distance 与独立水深

将地球近似为半径 $R = 6371000\ \mathrm{m}$ 的球。令 $\phi_1$、$\phi_2$ 为两点纬度，$\Delta\phi$、$\Delta\lambda$ 为纬度差与经度差，均换算为 radians。haversine formula 中的无量纲量为

$$
\chi = \sin^2\left(\frac{\Delta\phi}{2}\right) +
\cos\phi_1 \cos\phi_2 \sin^2\left(\frac{\Delta\lambda}{2}\right).
$$

沿球面的 great-circle distance 为

$$
D = 2R\arcsin\left(\sqrt{\chi}\right) \approx 552256\ \mathrm{m}.
$$

取重力加速度 $g = 9.81\ \mathrm{m}/\mathrm{s}^2$。NOAA 站点表给出接收点水深 $H = 5500\ \mathrm{m}$。下文把它作为整条路径的水深近似。该值独立于站点到时，因此可以用来检验传播时间。

## 3 数学模型与初边值条件

### 3.1 定义未知量

$x$ 是沿路径的坐标（m，正向朝测站）。$t$ 是自 $t_s$ 起经过的时间（s）。$H$ 为静水深度，$\eta(x,t)$ 为相对静水面的高程（m），$u(x,t)$ 为 depth-averaged horizontal velocity（m/s）。假设振幅远小于水深、典型水平波长远大于水深、底部平坦、压力近似 hydrostatic，并忽略摩擦和横向变化。水柱高度 residual 在这些假设下用作 $\eta$ 的观测代理。

### 3.2 由质量守恒得到第一式

单位横向宽度的体积通量为 $(H+\eta)u$。小区间的储量变化等于净流入，故 $\eta_t+[(H+\eta)u]_x=0$。围绕静止状态保留一阶小量，舍去乘积 $\eta u$，并使用 constant $H$，得到 $\eta_t+Hu_x=0$。

### 3.3 由水平动量得到第二式

表面斜率引起的水平加速度为 $-g\eta_x$。去掉二阶平流项 $uu_x$ 后，$u_t = -g\eta_x$。对质量式求 $t$ 导数，对动量式求 $x$ 导数，消去 $u_{xt}$，得到

$$
\eta_{tt}=-Hu_{xt}=gH\eta_{xx}=c^2\eta_{xx}.
$$

这里 $c = \sqrt{gH}$ 为波速，单位为 m/s。代入平面波 $e^{\mathrm{i}(kx-\omega t)}$，其中 $k$ 为 wavenumber，$\omega$ 为 angular frequency，得到 $\omega^2 = c^2 k^2$。取 $k>0$ 和 $\omega = ck$，右行分支的 phase speed $\omega/k$ 与 group speed $\mathrm{d}\omega/\mathrm{d}k$ 都等于 $c$。

### 3.4 确定 source、initial data 和 boundary data

计算域为 $a \leq x \leq b$，其中 $a = -1500000\ \mathrm{m}$，$b = 1500000\ \mathrm{m}$。终时为 $T = 3300\ \mathrm{s}$。震中对应初始 pulse 的前缘 $x = 0$，测站位于 $x = D$。

设振幅 $A = 1\ \mathrm{m}$，宽度 $W = 120000\ \mathrm{m}$。在 $-W \leq x \leq 0$ 上定义

$$
f(x) = A\sin^2\left(\frac{\pi x}{W}\right).
$$

在该区间外令 $f(x)=0$。初始高程和初始高程变化率分别为

$$
\eta(x,0)=f(x),\qquad \eta_t(x,0)=-c f'(x).
$$

取 $\eta(x,t)=f(x-ct)$ 时，$\eta_t=-cf'(x-ct)$，所以该初值使 pulse 只向右传播。一阶系统中相应的初始水平流速为 $u(x,0)=cf(x)/H$。若改用 $\eta_t(x,0)=0$，则整线解分裂为等幅的左右两支。$A$、$W$ 与初始高程变化率均由理想源给定。Pulse 拼接处 $f$ 与 $f'$ 连续，二阶导数有跳跃，因此在拼接处按 weak sense 理解 wave equation。第 6.1 节另用 smooth solution 验证收敛阶。

对于 $0 \leq t \leq T$，两端取 homogeneous Dirichlet conditions

$$
\eta(a,t) = \eta(b,t) = 0.
$$

初始支撑远离两端，所以初始高程与高程变化率在端点均为零，满足 compatibility。至终时前缘仅到约 767 km，连续解在计算窗内一直远离两端，因此 $f(x-ct)$ 也是该 bounded IBVP 的精确解。隐式离散更新在代数上全域耦合，因此第 7.1 节用 exact trace 检验有限域上的离散误差。第 6 节使用区间 $[0,1]$ 上的 homogeneous Dirichlet standing wave 验证算法与边界。

### 3.5 能量恒等式及唯一性

令 $v=\eta_t$，即高程变化率（m/s）。将标量方程乘以 $v$ 并在 $[a,b]$ 上积分，得到能量及其变化率

$$
E(t) = \frac{1}{2}\int_a^b \left(v^2+c^2\eta_x^2\right) \mathrm{d}x.
$$

$$
E'(t)=c^2\left(v(b,t)\eta_x(b,t)-v(a,t)\eta_x(a,t)\right).
$$

第二式由 integration by parts 得出。端点高程始终固定，因此 $v(a,t)=v(b,t)=0$，从而 $E(t)=E(0)$。两个解具有相同初边值时，它们的差具有零初始能量，且能量保持为零，故其时间和空间导数都为零。差在端点为零，故处处为零。这给出唯一性，也为第 6.3 节的 fidelity diagnostic 提供依据。

## 4 空间离散与两种时间推进方法

### 4.1 Spatial discretisation 与边界

在 $[a,b]$ 上分 $N$ 等份，空间步长为 $h = (b-a)/N$，节点为 $x_j = a+jh$。将 $[0,T]$ 分为 $M$ 个相等的时间步，取 $\Delta t = T/M$ 与 $t_n = n\Delta t$。离散值 $q_j^n$ 近似 $\eta(x_j,t_n)$。每个时间层设 $q_0^n = q_N^n = 0$，时间推进只更新 $1 \leq j < N$ 的 interior vector。

对固定时刻的节点向量 $q$，记 $d = D_{xx}q$ 为由中心差分得到的二阶导数近似。其分量为

$$
d_j = \frac{q_{j-1}-2q_j+q_{j+1}}{h^2}.
$$

取光滑解的节点值 $q_j = \eta(x_j,t)$，对左右两个相邻节点作 Taylor expansion。相加后奇次项消去，得

$$
d_j = \eta_{xx}(x_j,t)+\frac{h^2}{12}\eta_{xxxx}(x_j,t)+O(h^4).
$$

在 interior vector 上定义 $B = c^2D_{xx}$，则 method of lines 给出 $q'=v$ 与 $v'=Bq$。由 $q_0=0$ 得第一行 $c^2(-2q_1+q_2)/h^2$，由 $q_N=0$ 得最后一行 $c^2(q_{N-2}-2q_{N-1})/h^2$。齐次边界使 boundary load 为零。

### 4.2 Scheme A，explicit leapfrog（LF）

用 centered difference 近似时间二阶导数，代入 $q'' = Bq$，解出下一层

$$
q^{n+1} = 2q^n-q^{n-1}+(\Delta t)^2 Bq^n.
$$

该式需要前两层。取 $q^0$ 与 $v^0$ 为初始高程及高程变化率的节点值。将 $q''(0)=Bq^0$ 代入 Taylor expansion，构造 start-up

$$
q^1 = q^0+\Delta t v^0+\frac{(\Delta t)^2}{2}Bq^0.
$$

每步只需最近邻 stencil，适合验证波传播与 CFL。光滑解代回归一化差分方程的 residual 为 $O(h^2+(\Delta t)^2)$，start-up 的单层误差为 $O((\Delta t)^3+(\Delta t)^2h^2)$。所有实验都用整数步数 $M$ 与统一步长 $\Delta t = T/M$，恰好走到 $T$。

### 4.3 Scheme B，implicit midpoint（MP）

对一阶系统在步中点估计斜率。令 $w=(v^{n+1}+v^n)/2$，则高程与高程变化率满足

$$
q^{n+1}-q^n = \Delta t w,\qquad
v^{n+1}-v^n = \frac{\Delta t}{2} B(q^{n+1}+q^n).
$$

先用 $q^{n+1}=q^n+\Delta t w$ 与 $v^{n+1}=2w-v^n$ 消去新一层的未知量。整理得关于 $w$ 的 linear system，其中 $I$ 为 identity matrix

$$
\left(I-\frac{(\Delta t)^2}{4}B\right)w
= v^n + \frac{\Delta t}{2}Bq^n.
$$

解出 $w$ 后，代入上面的两条更新式得到 $q^{n+1}$ 和 $v^{n+1}$。从 $(q^0,v^0)$ 直接开始。对这个 linear autonomous system，midpoint 与 trapezoidal rule（Crank–Nicolson）等价。中点 quadrature 的单步积分误差为 $O((\Delta t)^3)$，固定空间网格上的 global time order 为 2。

两种 integrator 在各自的稳定范围内保留单一 mode 的振幅，但 phase 和稳定域不同。Implicit midpoint 的矩阵固定、对称正定且 tridiagonal。脚本采用 SciPy 的 direct sparse LU，使用默认 pivoting 与 float64，在每次运行中分解一次并逐步回代。网格、边界、start-up、右端、detector 和诊断均由代码显式给出。

## 5 Stability、dispersion 与 convergence 分析

### 5.1 用实际边界允许的所有 modes

齐次 Dirichlet 条件选出 $s_j^{(m)}=\sin(m\pi j/N)$，$m=1,\ldots,N-1$。令 $k_m=m\pi/(b-a)$。把该向量代入三点 stencil，利用 $\sin(\alpha-\beta)+\sin(\alpha+\beta)=2\sin\alpha\cos\beta$，得到

$$
Bs^{(m)}=-\omega_h^2s^{(m)},\qquad
\omega_h=\frac{2c}{h}\sin(k_mh/2).
$$

因此每个 modal coefficient $a_m$ 单独满足 $a_m'' = -\omega_h^2 a_m$。这些 modes 构成 interior vector 空间的正交基，所以逐 mode 的分析涵盖实际 boundary closure。连续频率 $ck_m$ 与半离散频率 $\omega_h$ 已有差别，这是 spatial dispersion。

### 5.2 LF 的条件来自哪里

令 $G$ 为单步 amplification factor。将 $a_m^n=G^n$ 代入 recurrence 得

$$
G^2-\left[2-(\omega_h\Delta t)^2\right]G+1 = 0.
$$

两根之积为 1。当 $0 < \omega_h\Delta t < 2$ 时，两根为 $e^{\pm\mathrm{i}\theta_L}$，单一 mode 有界。其 angle 和 Courant number 为

$$
\theta_L = 2\arcsin\left(\nu\sin\left(\frac{k_m h}{2}\right)\right),
\qquad \nu = \frac{c\Delta t}{h}.
$$

当 $\omega_h\Delta t > 2$ 时，至少一根的 modulus 大于 1。固定网格的最大 $\sin(k_m h/2)$ 为 $\cos(\pi/(2N))$。最高频恰好满足 $\omega_h\Delta t = 2$ 时会出现重根，可能导致线性增长。网格族通用的 CFL 条件是 $\nu \leq 1$，其中固定 $\nu<1$ 时可得到一致的正能量控制。对齐次边界、均匀网格和终时整步对齐的 sine benchmark，$\nu=1$ 给出 $\theta_L = k_m h$。第 6.3 节用 $\nu=0.5$ 量化 phase error。

定义 discrete inner product 为 $\langle y,z\rangle_h = h\sum_j y_jz_j$，相应的 discrete norm 为 $\lVert z\rVert_h = \sqrt{\langle z,z\rangle_h}$。在每条边上用 forward difference $D_{+}q_j=(q_{j+1}-q_j)/h$ 计算梯度，梯度求和遍历 $j=0,\ldots,N-1$。

把 recurrence 与 $q^{n+1}-q^{n-1}$ 作离散内积，再用 summation by parts，得到相邻半步相等的 discrete energy

$$
E_L^{n+1/2}
= \frac{1}{2}\left\lVert \frac{q^{n+1}-q^n}{\Delta t}\right\rVert_h^2 +
\frac{c^2}{2}\bigl\langle D_{+}q^{n+1}, D_{+}q^n\bigr\rangle_h.
$$

交叉项可写成平均梯度的平方减去梯度差平方的四分之一。结合 $\lVert D_{+}z\rVert_h \leq 2\lVert z\rVert_h/h$，可将能量中的速度平方项从下方以 $(1-\nu^2)/2$ 为系数控制。该系数在固定 $\nu<1$ 时为正，因此这个 invariant 可以限制离散速度与平均梯度。

### 5.3 MP 为什么没有 finite CFL restriction

对每个 oscillator 的一阶复特征值 $\mathrm{i}\omega_h$，其 amplification factor、modulus 和 angle 分别为

$$
G_M = \frac{1+\mathrm{i}\omega_h\Delta t/2}{1-\mathrm{i}\omega_h\Delta t/2},
\qquad \lvert G_M\rvert = 1,\qquad \theta_M=2\arctan(\omega_h\Delta t/2).
$$

对任意正步长，上式都成立。也可将动能差写成 $v^{n+1}-v^n$ 与平均速度的内积，将势能差写成梯度差与平均梯度的内积。代入两条 midpoint 更新，利用 $B$ 的对称性与 $\langle q,-Bq\rangle_h=c^2\lVert D_{+}q\rVert_h^2$，两项正好抵消。因此下式保持不变

$$
E_M^n = \frac{1}{2}\lVert v^n\rVert_h^2+\frac{c^2}{2}\lVert D_{+}q^n\rVert_h^2.
$$

对两组初值之差同样成立，给出 energy-norm stability。步长增加时，$\theta_M$ 仍有界，精确的单步相位 $\omega_h\Delta t$ 则随步长线性增加，两者的差会增大。

### 5.4 用频率解释 accumulated error

两种 scheme 的 numerical angular frequency 均为 $\widetilde{\omega}=\theta/\Delta t$，numerical phase speed 为 $\widetilde c_p=\widetilde{\omega}/k_m$。经过时间 $T$，相位差为 $(\widetilde{\omega}-ck_m)T$。固定传播距离 $S$，同一 crest 的延迟为 $S(1/\widetilde c_p-1/c)$。第 7.3 节代入具体参数计算延迟。Stability 控制扰动增长，dispersion 描述不同波数的相位速度，dissipation 描述振幅衰减。即使 $\lvert G\rvert=1$，小频差仍会逐周期累积。

### 5.5 从 consistency 到 convergence

对足够光滑且与边界相容的解，中心空间差分与两个时间更新都给出二阶近似。将精确解的节点值代入差分式，得到 truncation residual。误差满足同一线性更新，受初始误差与 residual 驱动。在固定终时及相应的 stability、start-up 和 boundary closure 条件下，预期误差为 $O(h^2+(\Delta t)^2)$。第 6.1 节分别验证空间与时间的阶数。

## 6 数值验证与成本比较

### 6.1 Smooth reference 与 separated refinements

课程 benchmark 取 $a=0$、$b=1$、$c=1$（无量纲），初始高程为 $\eta(x,0)=\sin(\pi x)$，高程变化率为 $v(x,0)=0$。代入 PDE、初值和两个端点，可验证精确解为 $\eta(x,t)=\sin(\pi x)\cos(\pi t)$。

在终时 $T=0.375$，比较数值解与 reference solution $q_{\mathrm{ref}}$。误差和步长减半时的 observed order 为

$$
e_\infty = \max_{1\leq j<N}\lvert q_j^M-q_{\mathrm{ref}}(x_j,T)\rvert,
\qquad
p = \log_2\left(\frac{e_{\mathrm{coarse}}}{e_{\mathrm{fine}}}\right).
$$

空间 refinement 固定 $M=1536$，对照 continuous exact solution。时间 refinement 固定 $N=64$，以同一空间网格的 exact semidiscrete solution 为 reference。

| Refinement | 空间区间数 $N$ | 时间步数 $M$ | LF 的 $e_\infty$ | MP 的 $e_\infty$ |
|---|---:|---:|---:|---:|
| Spatial | 16 | 1536 | $1.747\times 10^{-3}$ | $1.747\times 10^{-3}$ |
| Spatial | 32 | 1536 | $4.370\times 10^{-4}$ | $4.371\times 10^{-4}$ |
| Spatial | 64 | 1536 | $1.092\times 10^{-4}$ | $1.093\times 10^{-4}$ |
| Spatial | 128 | 1536 | $2.729\times 10^{-5}$ | $2.737\times 10^{-5}$ |
| Temporal | 64 | 32 | $6.146\times 10^{-5}$ | $1.229\times 10^{-4}$ |
| Temporal | 64 | 64 | $1.536\times 10^{-5}$ | $3.072\times 10^{-5}$ |
| Temporal | 64 | 128 | $3.840\times 10^{-6}$ | $7.681\times 10^{-6}$ |
| Temporal | 64 | 256 | $9.601\times 10^{-7}$ | $1.920\times 10^{-6}$ |

空间实验最细网格的纯空间误差为 $\lvert\cos(\omega_h T)-\cos(\pi T)\rvert \approx 2.732\times 10^{-5}$。表中两种结果与其相差均小于 $6\times 10^{-8}$，说明 temporal error 已压低。时间实验的 reference 为 $q_{\mathrm{ref}}(x_j,T)=\sin(\pi x_j)\cos(\omega_h T)$，该解恰好满足同一空间网格的半离散 ODE，因而隔离了 temporal error。两法的 spatial orders 均在 1.997–2.002 内，temporal orders 均在 1.999–2.001 内。成本实验则固定 $\nu$，同时调整空间与时间分辨率。

### 6.2 一个确实可能失败的 stability test

取 $N=64$、最高 admissible sine mode $m=63$、零初速度。在同一网格上各跑 100 步，记录步 1–100 的最大绝对振幅，初始最大值为 1。这一 stress test 直接激发最先失稳的波数。

| $\nu$ | LF 最大振幅 | MP 最大振幅 |
|---:|---:|---:|
| 0.95 | 0.99995 | 0.99981 |
| 1.05 | $9.27\times10^{26}$ | 0.99994 |
| 3.00 | —（未运行） | 0.99983 |

若 LF 在界限以下出现明显指数增长，应检查边界、系数和实现。越界实验选用最高频的 sine mode，因为低频 mode 即使越过全局 CFL 条件，也可能仍满足自己的稳定条件。MP 的结果与其能量恒等式一致。

### 6.3 Long-time phase、amplitude 与 energy

取 $N=80$、$m=8$、$\nu=0.5$，即每波长 20 个网格，运行 **50 个连续模型周期**。每步将解投影到初始 sine 向量 $s$，得到 $a_n=(q^n\cdot s)/(s\cdot s)$。为恢复相位，MP 使用正交分量

$$
z_n = -\frac{v^n\cdot s}{\omega_h(s\cdot s)}.
$$

LF 根据 cosine 的差角公式取

$$
z_n = \frac{a_{n-1}-a_n\cos\theta_L}{\sin\theta_L}.
$$

用 $\operatorname{atan2}(z_n,a_n)$ 计算相位，并逐步 unwrap，使累计相位能够跨过整周期。Amplitude 为 $\sqrt{a_n^2+z_n^2}$。Energy 使用各自的 invariant。

| Scheme | 终点 phase error (rad) | 最大 amplitude error | 最大 relative energy drift（相对首个记录值） |
|---|---:|---:|---:|
| LF | −0.97044 | $4.8\times10^{-15}$ | $6.8\times10^{-15}$ |
| MP | −1.92604 | $2.3\times10^{-15}$ | $3.8\times10^{-15}$ |

两种 scheme 的 amplitude 与 energy 都只出现 round-off 量级的误差。MP 在这组参数上比 LF 多落后约 0.956 rad。用第 5 节的 frequency formula 可独立计算相位差。LF 在 $\nu=0.5$ 时，时间色散部分抵消空间色散。MP 的时间与空间色散都使数值频率变小。

### 6.4 Matched cost–accuracy

使用同一 smooth test、终时 $T=0.375$ 和 $\nu=0.5$，以 $e_\infty\leq 10^{-4}$ 为目标，依次测试 $N=16,32,64,128$。取候选中第一个达标的配置。Wall-clock time 包括推进初始化与 MP factorization。每个配置测七次取 median，数据读取在计时区间之外。

| Scheme | 首个达标 $N$ | 时间步数 | 实际误差 | 本次运行 median |
|---|---:|---:|---:|---:|
| LF | 64 | 48 | $8.196\times10^{-5}$ | 0.63 ms |
| MP | 128 | 96 | $4.098\times10^{-5}$ | 1.55 ms |

比较结论限定在这组 smooth data、网格候选、实现和误差目标。计时会随机器波动。在相同目标下，同时报告实际误差与工作量，才能区分“每步贵”和“需要更多步”。

## 7 研究结果

### 7.1 问题一　Constant-depth model 能否解释实测到时？

波速 $c=\sqrt{gH}\approx 232.28\ \mathrm{m}/\mathrm{s}$ 给出 **wavefront** travel time $D/c\approx 2377.5\ \mathrm{s}$，即 39 min 37.5 s。以下以同一到时定义计算模型与观测之间的 residual。

对模型也使用第 2.2 节的 detector。第 3.4 节的 right-moving pulse 在前缘后方 $d$ 处的高程为 $A\sin^2(\pi d/W)$。取上升段首次达到 $y_{\mathrm{th}}$ 的位置，解得前缘越过测站后还需传播

$$
d = \frac{W}{\pi}\arcsin\left(\sqrt{\frac{y_{\mathrm{th}}}{A}}\right).
$$

因此，连续模型达到 threshold 的传播时间为 $(D+d)/c\approx 2430.4\ \mathrm{s}$。在观测的 UTC 时刻对模型采样，并用两点持续规则，得到模型 arrival 为 06:27:00 UTC，对应 $T_{\mathrm{model}}=2437\ \mathrm{s}$。定义 signed arrival-time residual 为

$$
e_{\mathrm{arr}} = T_{\mathrm{model}}-T_{\mathrm{obs}}
= (2437-1717)\ \mathrm{s} = +720\ \mathrm{s}.
$$

用独立给出的 5500 m proxy 做 **test**，得到的误差超过容差。若假设 observed arrival 对应 wavefront，并用它反推水深，则

$$
H_{\mathrm{app}} = \frac{D^2}{gT_{\mathrm{obs}}^2}
\approx 10546\ \mathrm{m}.
$$

这是条件性的 **inference**，回代至同一个观测会得到零残差。按连续 pulse 的 threshold 拟合时，应把分子中的 $D^2$ 换成 $(D+d)^2$。用按分钟采样的 detector 拟合时，一段深度都可能给出同一分钟。沿程真实水深还需要独立数据验证。

将 1D pulse 推进至 3300 s。在每一时间层对 $D$ 作 linear spatial interpolation，再在观测时刻作 linear temporal interpolation。对解析解与两个 numerical traces 使用相同 detector。下表的高度误差是分析窗中所有采样时刻相对 $f(D-ct)$ 的最大误差，单位 m。

| $h$ | LF 到时 / 高度误差 | MP 到时 / 高度误差 | 解析 pulse 到时 |
|---:|---|---|---|
| 2 km | 06:27 / 0.01141 | 06:27 / 0.01947 | 06:27 |
| 1 km | 06:27 / 0.00319 | 06:27 / 0.00567 | 06:27 |

加密后，两个 trace 的高度误差均减小。两档网格给出的检测分钟均与解析解一致，因此在指定 detector 与 pulse 下，12 min residual 已存在于连续模型。到时比较的分辨率为 1 min。

### 7.2 问题二　Depth、source time、geometry、sampling、threshold 各影响多少？

令 $t_{\mathrm{front}}=t_s+D/\sqrt{gH}$ 为前缘到达测站的 UTC 时刻。固定 $g$，对 $t_s$、$D$、$H$ 作一阶微扰，得

$$
\delta t_{\mathrm{front}}\simeq \delta t_s+
\frac{\delta D}{c}-\frac{D}{2cH}\delta H.
$$

正值表示 UTC 到时变晚。下表的 depth 和 geometry 采用情景扰动。Threshold 与 sampling 的结果来自对同一条观测记录的重算。

| 改变的量 | 数值结果 | 如何读这个变化 |
|---|---|---|
| $H=4500,5500,6500$ m | front travel time 为 43.81、39.63、36.45 min | 路径深度越大，long-wave speed 越快；站点深度只测了终点。 |
| $t_s$ 平移 ±120 s | predicted UTC front 同向平移 ±120 s。实测 UTC 固定时，反推 travel time 反向变化 ∓120 s。 | Earthquake origin 与有效 tsunami launch 的差异直接进入推断。 |
| 有效 $D$ 取基准的 90%、100%、110% | front time 为 35.66、39.63、43.59 min | 90% 情景代表有效源位置更靠近测站。Great-circle distance 已经是固定端点之间的球面最短路径。 |
| 正向阈值 0.05、0.10、0.20、0.30、0.50 m | observed arrival 依次为 06:15、06:15、06:15、06:16、06:17 | 较高阈值推迟了本例的检出。正式比较时，模型与观测要用相同阈值。 |
| 将分钟记录每隔一点抽样 | 偶数分钟子序列检出 06:16，奇数分钟子序列检出 06:13 | 奇数子序列跳过 06:14 的回落，06:13 与 06:15 变成连续两点。两点规则的持续时间也随 cadence 改变。 |

若用单站到时估深，设 $T_{\mathrm{obs}}$ 为根据选定的起点和 detector 算出的 travel time。对 $H_{\mathrm{app}}$ 取对数微分，得到

$$
\frac{\delta H_{\mathrm{app}}}{H_{\mathrm{app}}}
\simeq 2\frac{\delta D}{D}-2\frac{\delta T_{\mathrm{obs}}}{T_{\mathrm{obs}}}.
$$

将有效距离设为 $[0.9D,1.1D]$，取上述采样与阈值产生的 UTC 06:13–06:17，再对起点独立加 ±120 s，得到 travel time 范围 1477–1957 s。代入 $D^2/(gT_{\mathrm{obs}}^2)$，得到情景端点组合下的 apparent depth 范围约为 **6.58–17.24 km**。

对水深缓慢变化的给定路径，令 $s$ 为沿路径的弧长，$L$ 为路径总长。几何光学近似给出 travel time

$$
T_{\mathrm{path}} \approx \int_0^L \frac{\mathrm{d}s}{\sqrt{gH(s)}}.
$$

浅水段每公里用时更长，因此终点水深或算术平均深度与沿程 travel time 之间没有直接等价关系。

### 7.3 问题三　两种稳定的 scheme 在 ocean-basin distance 上的 phase 差异

Phase 差异取决于 wavelength、分辨率、步长和传播距离。取 wavelength 100 km、$h=5\ \mathrm{km}$（每波长 20 个网格）、Courant number $\nu=0.5$、$c\approx 232.28\ \mathrm{m}/\mathrm{s}$。代入第 5 节的频率与 crest 延迟公式。跟踪同一 sinusoidal crest，传播 5000 km 后，leapfrog 比连续模型晚约 **66.7 s**，implicit midpoint 晚约 **132.8 s**。两者相差约 **66.1 s**，超过观测到时窗的一个采样间隔。两者各自的 phase lag 均在 ±3 min 以内。

这个计算量化了 basin-scale single-mode phase。实际 552 km 路径的 pulse 包含多个频率，arrival 还受阈值影响。第 7.1 节的 station trace 显示，两法在实际路径上给出的检测分钟一致。

## 8 结论与模型局限

对于 DART 21418，模型预计 06:27 UTC 检出，观测在 06:15 UTC 检出，signed arrival-time residual 为 **+12 min**。这超过了本例采用的 ±3 min 判据。相同初边值下，解析 pulse 和两种加密后的 numerical solutions 都给出相同的检测分钟。由此可将偏差定位到物理模型与观测定义这一层。

单站到时同时受到有效震源、传播路径、沿程水深及 detector 影响。一个 arrival 无法分别确定这些量。窗口选择还排除了更早的压力异常，因此本结论仅适用于所定义的 sustained positive arrival。

下一项检验可从独立 bathymetry 沿同一路径提取 $H(s)$。在相同的有效源、detector 和 station 下，用第 7.2 节的 $T_{\mathrm{path}}$ 替代 $D/c$，估计 residual 会如何变化。第二个独立测站可进一步检验 fitted speed 能否 transfer 到另一条路径。

## 参考资料与数据来源

- NOAA/NCEI 的 *March 11, 2011 DART® Data* 给出事件、坐标、DART 21418 的水深、文件格式、单位及潮汐处理方式。本文用 station ID、文件名与 SHA-256 标识所用数据。原数据访问日期为 2026-11-30，发布条款见 NOAA disclaimer。[事件与站点表](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html) · [NOAA NGDC disclaimers](https://www.ngdc.noaa.gov/ngdcinfo/privacy.html)
- 本例使用 NOAA 的 2011 年 3 月 1–20 日序列中 3 月 11 日 UTC 的基线区间与分析窗，读取年月日、时分秒和第 10 列。数据已换算为 m water column。原序列的 cadence 有变化，60 s 等距只在所用分析窗检验。代码校验并缓存原文件。2 min 情景使用实际样本的子序列。[21418 原始发布文件](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/dart21418_20110301to20110320_meter.txt)
- *real_world_problem_pack.pdf* pp. 1–2、3–4、7 给出 formulation gate、Topic 2 与 reflection。*Project_3_Brief.pdf* pp. 1–4 规定 evidence chain、分工与交付。*problem_pack.pdf* 的 Wave equation 与 Non-negotiable evidence 涉及 standing wave、start-up、整步对齐及 phase。*Lecture 5 supplementary.pdf* 给出从 IBVP、discrete operator 到 separated error 的分析顺序。*Tutorial 10 supplementary.pdf* 提供边界消元、semidiscrete system、modal stability 与残差验证的方法。本文针对 wave operator 重新推导离散式与稳定条件。

## 附录 A　研究问题的演变

**Q0**　“一维模型能解释海啸到时吗？” 缺少对象和精度标准。

**Q1**　指定 21418、源时间、路径、水深 proxy 与 ±3 min 容差，形成可反驳的单站 test。

**Q2**　发现早期压力异常，而且 sampling phase 会改变首次持续越阈，故将结论限定为“06:00–06:40 UTC 窗内首次持续正向异常”。窗口选择与确认规则均源于回顾性分析。

## 附录 B　Claim Audit 与团队提交材料

下表列出 AI 辅助推导与实现中可复核的主张。提交时，队员补入实际复算人、输出与 disposition，并附 AI log、peer challenge 和每位队员的 Individual Contribution Statement（ICS）。按 brief，Week 10 将 memo 存入团队仓库，Week 11 收集 peer challenge。正式提交物为带 appendices 的报告 PDF、含 README 和代码的 archive，以及 slides PDF。

| AI 辅助内容 | 独立于原主张的检查 | 本例证据与判断 |
|---|---|---|
| 05:46:23 为起点，检测为 06:15 | 对照 NOAA 事件页及 06:13–06:16 四行原值与 baseline | 指定窗和规则下，残差为 +720 s |
| 两法二阶 | 用 PDE exact solution 检空间，用 semidiscrete exact solution 检时间 | 四级误差各约缩小四倍 |
| MP 对任意正步长有能量界，LF 受 CFL 限制 | 解析 spectrum 配合最高频实际运行 | $\nu=1.05$ 时 LF 失稳。MP 试验与证明一致。 |
| energy 小漂移不能推出 phase 准确 | 比较积累相位与由 amplification angle 推出的预测 | 50 周期后两法均有可测 phase lag |
| 该站水深 proxy 未达到容差 | 先由 exact pulse 直接求到时，再独立做两种离散计算 | 解析与计算均得到 06:27，单站无法辨别几何、水深与源的各自贡献 |

## 附录 C　复现命令与完整代码

在包含 README.md 的目录中，用 Bash 或 Zsh 运行下列命令。需要 Python 3、NumPy 和 SciPy。本例使用的版本为 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。首次运行从 NOAA 取得原文件，之后用同目录下经过 SHA-256 校验的数据离线复算。脚本输出的 UTC 秒数自当日 00:00 起算，23220 对应 06:27。计时与接近 machine precision 的数值可能因平台而异。

```bash
python3 - <<'PY'
from pathlib import Path

readme = Path("README.md")
lines = readme.read_text(encoding="utf-8").splitlines()
opening = lines.index("<!-- BEGIN RUN -->") + 1
if lines[opening] != "```python":
    raise ValueError("The Python code block must follow the reproduction marker.")
closing = lines.index("```", opening + 1)
program = "\n".join(lines[opening + 1:closing])
exec(compile(program, str(readme), "exec"))
PY
```

<!-- BEGIN RUN -->
```python
import datetime as dt
import hashlib
import urllib.request
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu

# Every vector stores interior values only; both boundary values are zero.
def evolution(q, v, h, c, T, steps, method, watch=None):
    k = T / steps
    lap = lambda y: (np.diff(np.pad(y, 1), n=2)) * (c / h)**2
    if method == "LF":
        prev = q.copy()
        q = q + k*v + 0.5*k*k*lap(q)
        for n in range(1, steps+1):
            if watch:
                watch(n, q, prev)
            if n < steps:
                prev, q = q, 2*q-prev+k*k*lap(q)
    else:
        size = len(q)
        A = diags([np.ones(size-1), -2*np.ones(size), np.ones(size-1)],
                  [-1,0,1],format="csc")*(c/h)**2
        solve = splu(eye(size,format="csc")-k*k*A/4).solve
        for n in range(1, steps+1):
            mid_v = solve(v + (k/2)*(A@q))
            q = q + k*mid_v
            v = 2*mid_v-v
            if watch:
                watch(n,q,v)
    return q

def sine(N,m=1):
    return np.sin(m*np.pi*np.arange(1,N)/N)

def numerical():
    for method in ("LF","MP"):
        T = 0.375
        for study in ("space","time"):
            errors = []
            for i in range(4):
                N = 16*2**i if study=="space" else 64
                steps = 1536 if study=="space" else 32*2**i
                f = sine(N)
                w = np.pi if study=="space" else 2*N*np.sin(np.pi/(2*N))
                q = evolution(f,0*f,1/N,1,T,steps,method)
                errors.append(max(abs(q-f*np.cos(w*T))))
            print(method,study,errors,"orders",np.log2(np.array(errors[:-1])/errors[1:]))
        N,m,nu = 80,8,0.5
        k = nu/N
        w = m*np.pi
        wh = 2*N*np.sin(w/(2*N))
        angle = 2*(np.arcsin(k*wh/2) if method=="LF" else np.arctan(k*wh/2))
        phases,amps,energies = [0.],[],[]
        f = sine(N,m)
        def diagnostic(n,q,aux):
            a,b = (s@f/(f@f) for s in (q,aux))
            if method=="LF":
                z = (b-a*np.cos(angle))/np.sin(angle)
                E = (np.sum(((q-aux)/k)**2)/N+
                     N*np.diff(np.pad(q,1))@np.diff(np.pad(aux,1)))/2
            else:
                z = -b/wh
                E = (aux@aux/N + N*np.sum(np.diff(np.pad(q,1))**2))/2
            phases.append(np.arctan2(z,a))
            amps.append(np.hypot(a,z))
            energies.append(E)
        steps = round(50*(2*np.pi/w)/k)
        evolution(f,0*f,1/N,1,k*steps,steps,method,diagnostic)
        print(method,"phase, amplitude error, energy drift",
              np.unwrap(phases)[-1]-w*k*steps,max(abs(np.array(amps)-1)),
              max(abs(np.array(energies)/energies[0]-1)))
        for nu in (0.95,1.05,3.0) if method=="MP" else (0.95,1.05):
            f = sine(64,63)
            hist = []
            evolution(f,0*f,1/64,1,100*nu/64,100,method,
                      lambda n,q,b: hist.append(max(abs(q))))
            print(method,"high mode",nu,max(hist))
        for N in (16,32,64,128):
            f = sine(N)
            steps = round(2*T*N)
            times = []
            for _ in range(7):
                start = perf_counter()
                q = evolution(f,0*f,1/N,1,T,steps,method)
                times.append(perf_counter()-start)
            err = max(abs(q-f*np.cos(np.pi*T)))
            if err<=1e-4:
                print(method,"first cost pass",N,steps,err,np.median(times))
                break

def record():
    name = "dart21418_20110301to20110320_meter.txt"
    data_path = Path(name)
    cached = data_path.exists()
    if cached:
        data = data_path.read_bytes()
    else:
        url = "https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/" + name
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
    expected_sha256 = "137061048c0d92b459f9e4ce865193bddf063309841e1876070a63bf3a269333"
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {name}.")
    if not cached:
        data_path.write_bytes(data)

    a = np.loadtxt(data_path)
    event_day = (a[:, 1] == 2011) & (a[:, 2] == 3) & (a[:, 3] == 11)
    a = a[event_day]
    t = a[:, 4] * 3600 + a[:, 5] * 60 + a[:, 6]
    r = a[:, 9]
    baseline_window = (t >= 5 * 3600) & (t < 5 * 3600 + 45 * 60)
    base = np.median(r[baseline_window])
    print("baseline", base)

    def detect(times, values, threshold, cadence=60):
        above = values >= threshold
        consecutive = np.diff(times) == cadence
        hits = np.flatnonzero(above[:-1] & above[1:] & consecutive)
        if hits.size == 0:
            raise ValueError("The window has no consecutive threshold exceedance.")
        return int(times[hits[0]])

    keep = (t >= 21600) & (t <= 24000)
    s, y = t[keep], r[keep] - base
    if not np.array_equal(s, np.arange(21600, 24001, 60)):
        raise ValueError("The observation window must contain one sample every 60 s.")
    for threshold in (0.05, 0.10, 0.20, 0.30, 0.50):
        arrival = dt.timedelta(seconds=detect(s, y, threshold))
        print("threshold", threshold, str(arrival))
    for offset in (0,1):
        arrival = detect(s[offset::2], y[offset::2], 0.10, cadence=120)
        print("2 min", offset, arrival)
    rad=np.deg2rad
    dlat,dlon=rad(38.718-38.322),rad(148.698-142.369)
    D=2*6371000*np.arcsin(np.sqrt(np.sin(dlat/2)**2+
        np.cos(rad(38.322))*np.cos(rad(38.718))*np.sin(dlon/2)**2))
    t0=5*3600+46*60+23
    tau=detect(s,y,.10)-t0
    c=np.sqrt(9.81*5500)
    W=120000
    def pulse(x):
        return np.where((x>=-W)&(x<=0),np.sin(np.pi*x/W)**2,0.)
    tm=s-t0
    exact=detect(s,pulse(D-c*tm),.10)
    print("D,c,tau,front,continuous threshold, sampled threshold, H_app",
          D,c,tau,D/c,(D+W*np.arcsin(np.sqrt(.1))/np.pi)/c,exact,(D/tau)**2/9.81)
    for h in (2000,1000):
        x=np.arange(-1500000+h,1500000,h,dtype=float)
        f=pulse(x)
        v=np.where((x>=-W)&(x<=0),-c*np.pi/W*np.sin(2*np.pi*x/W),0.)
        T=3300
        steps=int(np.ceil(T*c/(.5*h)))
        for method in ("LF","MP"):
            trace=[np.interp(D,x,f)]
            evolution(f,v,h,c,T,steps,method,
                      lambda n,q,b: trace.append(np.interp(D,x,q)))
            yy=np.interp(tm,np.linspace(0,T,steps+1),trace)
            print(method,h,"detected seconds UTC",detect(s,yy,.1),
                  "trace max error",max(abs(yy-pulse(D-c*tm))))

if __name__ == "__main__":
    numerical()
    record()
```
