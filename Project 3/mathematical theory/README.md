# MTH321 Project 3 · Topic 2｜用一维 wave model 能解释 2011 Tohoku tsunami 的到时吗？

以 2011 年 3 月 11 日的 NOAA 事件记录为 source record，以 DART 21418 为 receiving station。本文先按题包顺序回答七个 formulation questions，再逐题解答 Topic 2 的三个研究问题，最后给出支撑答案的 IBVP、两种 scheme 的推导、实测 verification 和可运行代码。

**本例的答案。** 以震源时刻 05:46:23 UTC 为零点，把测站水深 5500 m 当作整条路径的 constant-depth proxy，按同一检测规则得到模型到时 **06:27 UTC**，观测到时 **06:15 UTC**。模型晚 **12 min**，超过本文采用的 **±3 min** 容差。将空间步长从 2 km 减半至 1 km，两种 scheme 算出的检测分钟都没有改变。这个结果质疑的是“震中为起点、great-circle distance 为路程、站点水深代表整条路径、指定 pulse 代表源”的组合假设；一个测站无法单独判定哪条假设造成了差异。

## 一、Formulation gate：七个问题依次作答

| 原题 | 本研究的回答 |
|---|---|
| 1. 哪个实际判断由谁使用？ | 对研究深海记录的分析者，最直接的判断是：估计首次持续水位上升时，用单一速度与震中距离是否已经足够，还是需要引入沿程水深或有限震源？比较对象是事后观测。 |
| 2. Principal question 是什么？ | 把 DART 21418 的水深作为独立给定的路径水深，能否在 ±3 min 内解释该站记录中第一次持续正向水位异常的时刻？该问题可以在选择算法之前提出。 |
| 3. 测到了什么，缺少什么？ | NOAA 提供 UTC 时间、bottom-pressure 换算的水柱高度、fitted tide、residual、站点坐标和站点水深。事件记录给出震中和 origin time。沿程 bathymetry、有限震源的起动位置与时刻、源波形及每个早期异常的成因未由这一条站点序列唯一给出。 |
| 4. 最简单可辩护的 IBVP 是什么？ | 沿一条理想路径传播的 1D linear shallow-water wave，constant depth，右行紧支撑 pulse，远端边界。忽略二维折射、变深、复杂破裂、海岸反射及耗散。下文明确给出全部初边值。 |
| 5. 什么量可以区分两种结论？ | Quantity of interest 为模型与观测的 sustained-threshold arrival time 之差。绝对值 ≤180 s 表示这一组合在本判据下足够；超过 180 s 则其解释精度不足。180 s 是本例的分析选择，约为到时段的三个采样间隔，没有官方业务含义。 |
| 6. 怎样推翻结论？ | 保持 detector 与原始数据固定即可复查 residual。若改用合理采样或 source 定义就跨过容差，应降低结论强度。若 grid refinement 使模型 arrival 改变数分钟，则必须先解决数值误差，再讨论物理模型。 |
| 7. 三周内可行吗，有何 fallback？ | Week 11 完成数据处理、两种更新式与精确解测试；Week 12 完成 refinement、稳定性与敏感性；Week 13 完成独立复算、图表与答辩。较窄问题只保留一个站、一个独立水深和同一 detector，仍保留两种 scheme、stress test、分离 refinement、fidelity 和 matched cost。 |

## 二、Topic 2 的三个问题

### 问题 1｜Constant-depth speed 能否在给定容差内解释 observed travel time？

**Step 1 · 把观测变成一个可以复算的时间。** NOAA 事件页给出震中 $(38.322^\circ\mathrm N,142.369^\circ\mathrm E)$，测站为 $(38.718^\circ\mathrm N,148.698^\circ\mathrm E)$。使用文件第 10 列 residual（m water column，即观测减去 fitted tide），再减去 05:00–05:45 UTC 左闭右开区间的 median $b=-0.01603$ m。记修正值为 $y_i=r_i-b$。当地震发生后不久，05:49:30 至 05:50:00 的原 residual 先后为 −0.34631、+0.81869、−0.96497 m；若从震源时刻开始取绝对值首次越阈，就会选中这段快速交替的异常。单站记录不足以确定其物理来源。

本例研究其后的 sustained positive arrival。分析窗固定为 **06:00–06:40 UTC**，窗内每 60 s 一条，无缺样。取首对连续满足 $y_i,y_{i+1}\ge0.10$ m 的样本，以其中**第一个**的时间作为 arrival；确认要等到第二个样本。缺样会打断连续性。这个窗口与正向判据都是本次回顾性定义，可能忽略更早或负向的真实信号。

| UTC | 原 residual (m) | $y_i$ (m) | 判读 |
|---|---:|---:|---|
| 06:13 | 0.09420 | 0.11023 | 单点越阈 |
| 06:14 | −0.00742 | 0.00861 | 连续性中断 |
| 06:15 | 0.21762 | 0.23365 | 第一个被确认的越阈样本 |
| 06:16 | 0.36065 | 0.37668 | 确认 06:15 到时 |

因此 $T_{\rm obs}=06{:}15{:}00-05{:}46{:}23=1717$ s，即 **28 min 37 s**。这是 detector 在采样记录上的输出；连续信号何时开始偏离背景仍有不确定性。

**Step 2 · 用独立资料指定传播速度。** 地球近似为半径 $R=6371000$ m 的球。令 $\phi_1,\phi_2$ 为两点纬度，$\Delta\phi,\Delta\lambda$ 为纬度差与经度差，均换算为 radians。由 haversine formula，

$$
D=2R\arcsin\sqrt{\sin^2(\Delta\phi/2)+\cos\phi_1\cos\phi_2\sin^2(\Delta\lambda/2)}
=552256\ \mathrm m.
$$

取 $g=9.81\ \mathrm{m\,s^{-2}}$，$H=5500$ m 来自 NOAA 站点表，独立于 observed arrival。下节推导的 $c=\sqrt{gH}=232.28$ m/s 给出 **wavefront** travel time $D/c=2377.5$ s，即 39 min 37.5 s。单看 front 与 observed detector 的差为 +660.5 s，但两者对应不同事件。

**Step 3 · 给模型使用同一个 detector。** 下文取峰值 1 m、宽度 $W=120$ km 的右行 pulse。离开前缘的距离为 $d$ 时，其上升段高度为 $\sin^2(\pi d/W)$ m。达到 0.10 m 要再传播 $d=W\arcsin\sqrt{0.10}/\pi$，因此 continuous threshold time 为 $(D+d)/c=2430.4$ s。将模型在真实 UTC 采样时刻取值，再要求两点持续，得到 06:27:00。对应 travel time 为 2437 s。最终比较为

$$
e_{\rm arr}=T_{\rm model,det}-T_{\rm obs,det}=2437-1717=+720\ \mathrm s.
$$

**结论是一次 test。** 独立给出的 5500 m proxy 未达到容差。若反过来令 $D/\sqrt{gH}=1717$，会得到 $H_{\rm app}=D^2/(gT_{\rm obs}^2)=10546$ m。这是把 detected arrival 当作 front 的条件性 **inference**，用同一个观测回代得到零残差是代数恒等式。若拟合连续 pulse 的 threshold，应把分子中的 $D$ 换成 $D+d$；若拟合按分钟采样的 detector，通常是一段深度都给出同一分钟。任一结果都不能独立验证沿程真实水深。

### 问题 2｜Depth、source time、geometry、sampling、threshold 各影响多少？

从 $t_{\rm front}=t_s+D/\sqrt{gH}$ 出发，保持其他输入不变，可得

$$
\delta t_{\rm front}\simeq \delta t_s+
\frac{\delta D}{c}-\frac{D}{2cH}\delta H.
$$

正号表示 UTC 到时变晚。下表的 depth 和 geometry 是情景扰动；阈值与采样行来自同一条真实记录的重算。

| 改变的量 | 数值结果 | 如何读这个变化 |
|---|---|---|
| $H=4500,5500,6500$ m | front travel time 为 43.81、39.63、36.45 min | 路径深度越大，long-wave speed 越快；站点深度只测了终点。 |
| $t_s$ 平移 ±120 s | predicted UTC front 平移 ±120 s；固定实测 UTC 时，反推 travel time 反向变化 ∓120 s | earthquake origin 与有效 tsunami launch 的差异直接进入推断。 |
| 有效 $D$ 取基准的 90%、100%、110% | front time 为 35.66、39.63、43.59 min | 90% 情景代表有效源更近等假设；在相同两端点之间，球面最短距离不能再缩短 10%。 |
| 正向阈值 0.05、0.10、0.20、0.30、0.50 m | observed arrival 依次为 06:15、06:15、06:15、06:16、06:17 | 阈值升高通常会推迟这一波的检出；对每个阈值正式比较时，模型也要用同一阈值。 |
| 将分钟记录每隔一点抽样 | 偶数分钟子序列检出 06:16，奇数分钟子序列检出 06:13 | 奇数子序列跳过 06:14 的回落，06:13 与 06:15 变成连续两点。两点规则的持续时间也随 cadence 改变。 |

若将单站到时用于估深，取对数微分可得 $\delta H/H\simeq2\delta D/D-2\delta T/T$。举例将有效距离设为 $[0.9D,1.1D]$，取上述采样与阈值产生的 UTC 06:13–06:17，再对起点独立加 ±120 s，得到 $T\in[1477,1957]$ s。代入单调的 $D^2/(gT^2)$ 得 apparent depth 约 **6.58–17.24 km**。这是把各情景端点组合出的敏感性范围，没有概率或 confidence interval 的含义。对于缓变水深和给定传播路径，几何光学近似给出 $T\approx\int ds/\sqrt{gH(s)}$；浅水段每公里用时更长，直接把终点水深或算术平均深度代入都会丢掉该信息。

### 问题 3｜两个都稳定的 scheme，会在 ocean-basin distance 上给出显著不同的 phase 吗？

**可以，差异取决于 wavelength、分辨率、步长和传播距离。** 下面推导的离散频率给出一个可换算为秒的例子。取 wavelength 100 km、$h=5$ km（每波长 20 个网格）、Courant number $\nu=0.5$、$c=232.28$ m/s。跟踪同一 sinusoidal crest，传播 5000 km 后，leapfrog 比连续模型晚约 **66.7 s**，implicit midpoint 晚约 **132.8 s**，两者相差约 **66.1 s**，已超过该站到时窗的一个采样间隔。若判断标准取 ±3 min，则这两个 phase lag 各自均小于该容差。此例是 basin-scale **single-mode phase** 实验；实际 552 km 路径的 pulse 包含多个频率，arrival 还受阈值影响。两者之间的区别可由后文的实际 station trace 实验检验。

## 三、从物理守恒到完整的 IBVP

**1 · 定义未知量。** $x$ 是沿路径的距离（m，正向朝测站），$t$ 是自 origin 起经过的时间（s）；$H$ 为静水深度，$\eta(x,t)$ 为相对静水面的高程（m），$u(x,t)$ 为 depth-averaged horizontal velocity（m/s）。假设振幅远小于水深、典型水平波长远大于水深、底部平坦、压力近似 hydrostatic，并忽略摩擦和横向变化。水柱高度 residual 在这些假设下用作 $\eta$ 的观测代理。

**2 · 由质量守恒得到第一式。** 单位横向宽度的体积通量为 $(H+\eta)u$。小区间的储量变化等于净流入，故 $\eta_t+[(H+\eta)u]_x=0$。围绕静止状态保留一阶小量，舍去乘积 $\eta u$，并使用 constant $H$，得到 $\eta_t+Hu_x=0$。

**3 · 由水平动量得到第二式。** 表面斜率引起的水平加速度为 $-g\eta_x$。去掉二阶平流项 $uu_x$ 后，$u_t=-g\eta_x$。对质量式求 $t$ 导数，对动量式求 $x$ 导数消去 $u_{xt}$，得到

$$
\eta_{tt}=-Hu_{xt}=gH\eta_{xx}=c^2\eta_{xx}.
$$

代入平面波 $e^{i(kx-\omega t)}$，有 $\omega^2=c^2k^2$。右行分支 $k>0$ 有 phase speed $\omega/k=c$、group speed $d\omega/dk=c$。连续 constant-depth 模型中，这一分支的各波数都以同一速度传播。

**4 · 确定 source、initial data 和 boundary data。** 计算域 $-1500\le x\le1500$ km，时段 $0\le t\le3300$ s。震中对应理想 pulse 的前缘 $x=0$，测站 $x=D$。设振幅 $A=1$ m、$W=120000$ m，

$$
f(x)=\begin{cases}A\sin^2(\pi x/W),&-W\le x\le0,\\0,&\text{otherwise}.\end{cases}
\qquad \eta(x,0)=f(x),\quad \eta_t(x,0)=-cf'(x).
$$

选择初速度的原因是：若 $\eta(x,t)=f(x-ct)$，求导即得 $\eta_t=-cf'(x-ct)$，它恰好解 wave equation；在一阶系统中对应 $u(x,0)=c f(x)/H$。若改用 $\eta_t(x,0)=0$，则整线解分裂成等幅左右行两支。$A,W$ 与初速度是理想源假设，均未从该站波形校准。pulse 拼接处 $f,f'$ 连续，二阶导数有跳跃，因此它不承担证明光滑阶数的任务。

两端固定 $\eta=0$。初始支撑远离两端，所以 $f$ 与初速度在端点均为零，满足 compatibility。至终时前缘仅到约 767 km；连续解在计算窗内一直远离边界，不会收到反射。此时 $f(x-ct)$ 亦为该 bounded IBVP 的精确解。隐式离散更新在代数上全域耦合，因此下文直接用 exact trace 检验有限域上的总误差。另设 $[0,1]$ 齐次 Dirichlet 的 standing-wave benchmark，目的是验证算法与边界，两种实验的初值和物理解释不同。

**5 · 能量恒等式及唯一性。** 令 $v=\eta_t$（单位 m/s，是高程变化率，与水平流速 $u$ 含义不同）。将标量方程乘以 $v$ 并积分，利用 integration by parts，有

$$
E(t)=\tfrac12\int_a^b(v^2+c^2\eta_x^2)\,dx,\qquad
E'(t)=c^2[v\eta_x]_a^b.
$$

固定齐次端点使 $v=0$，因此 $E(t)=E(0)$。两解之差若初边值都为零，则其能量恒为零，故时间导数与空间导数都为零，端点固定进一步给出差恒零。这解释了唯一性，也给出了可检验的 fidelity diagnostic。它是标量 wave equation 的数学能量。

## 四、从 IBVP 推到两种 scheme

**Step 1 · Spatial discretisation 与边界。** 在 $[a,b]$ 上分 $N$ 等份，$h=(b-a)/N$，$x_j=a+jh$，$t_n=n\Delta t$。$q_j^n$ 近似 $\eta(x_j,t_n)$。两端各层均设 $q_0^n=q_N^n=0$；只对 $1\le j<N$ 的 interior vector $q$ 更新时间。左右 Taylor 展开相加，奇次项消去，得到

$$
(D_{xx}q)_j=(q_{j-1}-2q_j+q_{j+1})/h^2
=\eta_{xx}(x_j)+h^2\eta_{xxxx}(x_j)/12+O(h^4).
$$

最后的展开以光滑函数的节点值为输入。定义 $B=c^2D_{xx}$，则 method of lines 为 $q'=v,\ v'=Bq$。第一行是 $c^2(-2q_1+q_2)/h^2$，末行类似；这两行落实了边界条件。非零 Dirichlet 数据会产生边界载荷，本题选取的边界使载荷为零。

**Step 2 · Scheme A，explicit leapfrog（LF）。** 对时间用同样的 centered difference 并代入 PDE，

$$
q^{n+1}=2q^n-q^{n-1}+\Delta t^2 Bq^n.
$$

它需要过去两层。给定 $q^0=f$ 的节点值和初始高程变化率 $v^0$，由 $q''(0)=Bq^0$ 的 Taylor expansion 构造

$$
q^1=q^0+\Delta t\,v^0+\tfrac12\Delta t^2 Bq^0.
$$

每步只需最近邻 stencil，适合验证波传播与 CFL。光滑解代回归一化差分方程的 residual 为 $O(h^2+\Delta t^2)$，start-up 的单层误差为 $O(\Delta t^3+\Delta t^2 h^2)$。所有实验先选整数步数，再用 $\Delta t=T/M$，不在末尾缩短单独一步。

**Step 3 · Scheme B，implicit midpoint（MP）。** 对一阶系统在步中点估计斜率。令 $w=(v^{n+1}+v^n)/2$，则

$$
q^{n+1}-q^n=\Delta t\,w,\qquad
v^{n+1}-v^n=\Delta t\,B(q^{n+1}+q^n)/2.
$$

用第一式消去 $q^{n+1}$，用 $v^{n+1}=2w-v^n$ 消去新速度，整理得可执行的顺序

$$
(I-\tfrac14\Delta t^2 B)w=v^n+\tfrac12\Delta t Bq^n,
\qquad q^{n+1}=q^n+\Delta t w,\quad v^{n+1}=2w-v^n.
$$

从 $(q^0,v^0)$ 直接开始。对这个 linear autonomous system，midpoint 与 trapezoidal rule（Crank–Nicolson）相同。中点 quadrature 的单步积分误差为 $O(\Delta t^3)$，固定空间网格上 global time order 为 2。选择它是为了比较两种都能保留振幅、但具有不同 phase 和稳定域的 integrator。矩阵固定、对称正定且 tridiagonal；脚本只调用 SciPy 的 direct sparse LU，每次运行分解一次、每步回代，使用 float64 与默认 pivoting，没有迭代停止 tolerance。网格、边界、start-up、右端、detector 和诊断均由代码显式给出。

## 五、稳定性、dispersion 与 convergence 为什么是三件不同的事？

**1 · 用实际边界允许的所有 modes。** 齐次 Dirichlet 条件选出 $s_j^{(m)}=\sin(m\pi j/N)$，$m=1,\ldots,N-1$。令 $k_m=m\pi/(b-a)$。把该向量代入三点 stencil，利用 $\sin(\alpha-\beta)+\sin(\alpha+\beta)=2\sin\alpha\cos\beta$，得到

$$
Bs^{(m)}=-\omega_h^2s^{(m)},\qquad
\omega_h=\frac{2c}{h}\sin(k_mh/2).
$$

因此每个 modal coefficient $a_m$ 单独满足 $a_m''=-\omega_h^2 a_m$。这些 modes 构成 interior vector 空间的正交基，所以逐 mode 的分析涵盖了实际 boundary closure。连续频率 $ck_m$ 与 $\omega_h$ 已有差别，这是 spatial dispersion。

**2 · LF 的条件来自哪里？** 将 $a_m^n=G^n$ 代入 recurrence 得
$G^2-[2-(\omega_h\Delta t)^2]G+1=0$。两根之积为 1；当 $0<\omega_h\Delta t<2$ 时，两根为 $e^{\pm i\theta_L}$，振幅不会指数增长，且

$$
\theta_L=2\arcsin[\nu\sin(k_mh/2)],\qquad \nu=c\Delta t/h .
$$

超过 2 就有一根模大于 1。给定有限网格的最大 $\sin(k_mh/2)=\cos(\pi/(2N))$；在其临界等号处可能出现重根导致线性增长。对整个网格族，常用 $\nu\le1$，在固定 $\nu<1$ 时有一致的正能量控制。$\nu=1$ 的齐次、均匀、整步对齐光滑 sine benchmark 满足 $\theta_L=k_mh$，可出现 round-off 量级的 phase error；因此展示色散时用 $\nu=0.5$。

还可以把 recurrence 与 $q^{n+1}-q^{n-1}$ 作离散内积并用 summation by parts。定义 $\langle a,b\rangle_h=h\sum_j a_jb_j$，$D_+q_j=(q_{j+1}-q_j)/h$（梯度求和包括两端相邻的边）。整理后，相邻两个半步的下式相等：

$$
E_L^{n+1/2}=\tfrac12\|(q^{n+1}-q^n)/\Delta t\|_h^2+
\tfrac{c^2}{2}\langle D_+q^{n+1},D_+q^n\rangle_h .
$$

交叉项可写成平均梯度的平方减去梯度差平方的四分之一。配合 $\|D_+z\|_h\le2\|z\|_h/h$，速度平方项的下界系数为 $(1-\nu^2)/2$。这说明为什么“有一个 invariant”还需要检查它能否控制数值解。

**3 · MP 为什么没有 finite CFL restriction？** 对每个 oscillator 的一阶复特征值 $i\omega_h$，其 amplification factor 为

$$
G_M=\frac{1+i\omega_h\Delta t/2}{1-i\omega_h\Delta t/2},\qquad
|G_M|=1,\qquad \theta_M=2\arctan(\omega_h\Delta t/2).
$$

对任意正步长都成立。也可将动能差写成 $(v^{n+1}-v^n)$ 与平均速度的内积，将势能差写成梯度差与平均梯度的内积，代入两条 midpoint 更新。由于 $B$ 对称且 $\langle q,-Bq\rangle_h=c^2\|D_+q\|_h^2$，两项正好抵消，故 $E_M^n=(\|v^n\|_h^2+c^2\|D_+q^n\|_h^2)/2$ 保持不变。对两组初值之差同样成立，给出 energy-norm stability。取很大步长时，$\theta_M$ 仍有界，而准确相位应随步长增长，所以 unconditional stability 并不保证 phase accuracy。

**4 · 用频率解释 accumulated error。** 两种 scheme 的 numerical angular frequency 均为 $\widetilde\omega=\theta/\Delta t$，numerical phase speed 是 $\widetilde c_p=\widetilde\omega/k_m$。经过时间 $T$，相位差为 $(\widetilde\omega-ck_m)T$；固定传播距离 $S$，同一 crest 的延迟为 $S(1/\widetilde c_p-1/c)$。把问题 3 的参数代入即可复算秒数。stability 控制扰动增长，dispersion 描述不同波数的相位速度，dissipation 描述振幅衰减。即使 $|G|=1$，小频差仍会逐周期累积。

**5 · 从 consistency 到 convergence。** 对足够光滑且与边界相容的解，中心空间差分与两个时间更新都给出二阶近似。把正确解的节点值代入会产生 truncation residual；误差满足同一线性更新，受初始误差与 residual 驱动。固定终时、满足相应的 stability 条件时，逐步累积的误差受到控制，得到预期 $O(h^2+\Delta t^2)$。这里需要光滑性、正确的 start-up 和 boundary closure；不能凭一次相似的波形推出阶数。

## 六、实际验证与 measured results

### 6.1 Smooth reference 与 separated refinements

课程 benchmark 取 $a=0,b=1,c=1$（无量纲），$q(x,0)=\sin(\pi x)$，$v(x,0)=0$。代入 PDE 与两个端点，可逐项验证精确解 $q(x,t)=\sin(\pi x)\cos(\pi t)$。比较时用 $T=0.375$，误差 $e=\max_j|q_j^M-q_{\rm ref}(x_j,T)|$。相邻 refinement 的 observed order 为 $p=\log_2(e_{\rm coarse}/e_{\rm fine})$。

| 实验（左至右逐次加密） | LF 的四个误差 | MP 的四个误差 |
|---|---|---|
| Spatial：固定 $M=1536$，$N=16,32,64,128$，对照 continuous exact solution | 1.747e−3，4.370e−4，1.092e−4，2.729e−5 | 1.747e−3，4.371e−4，1.093e−4，2.737e−5 |
| Temporal：固定 $N=64$，$M=32,64,128,256$，对照同一空间网格的 exact semidiscrete solution | 6.146e−5，1.536e−5，3.840e−6，9.601e−7 | 1.229e−4，3.072e−5，7.681e−6，1.920e−6 |

空间实验最细网格上，解析的纯空间误差为 $|\cos(\omega_hT)-\cos(\pi T)|\approx2.732\times10^{-5}$，与表中两种结果相差均小于 $6\times10^{-8}$，时间误差已明显更小。时间实验采用 $q_{\rm ref}=\sin(\pi x_j)\cos(\omega_h T)$，因为它恰好解离散后的 ODE；这样无需靠极细网格压低 spatial error。两列的 spatial orders 均在 1.997–2.002 内，temporal orders 均在 1.999–2.001 内。同步保持 $\nu$ 不变的 refinement 会混合两种误差，所以另用于成本实验。

### 6.2 一个确实可能失败的 stability test

取 $N=64$、最高 admissible sine mode $m=63$、零初速度。在同一网格上各跑 100 步，记录步 1–100 的最大绝对振幅，初始最大值为 1。这一 stress test 直接激发最先失稳的波数。

| $\nu$ | LF 最大振幅 | MP 最大振幅 |
|---:|---:|---:|
| 0.95 | 0.99995 | 0.99981 |
| 1.05 | $9.27\times10^{26}$ | 0.99994 |
| 3.00 | 已由 1.05 的实验暴露失稳 | 0.99983 |

若低于界限时有明显指数增长，应检查边界、系数或实现；若超过界限却只试最低频 sine，看不到增长也不足以推翻推导。MP 的有限次试验是对其解析证明的数值检查。

### 6.3 Long-time fidelity：逐步测量 phase、amplitude、energy

取 $N=80,m=8,\nu=0.5$，即每波长 20 个网格，跑 **50 个连续模型周期**。每步把解投影在初始 sine 向量 $s$ 上，得到 $a_n=(q^n\cdot s)/(s\cdot s)$。MP 的正交分量是 $z_n=-(v^n\cdot s)/(\omega_h s\cdot s)$；LF 用 $z_n=(a_{n-1}-a_n\cos\theta_L)/\sin\theta_L$，这来自 cosine 的差角公式。用 $\operatorname{atan2}(z_n,a_n)$ 计算并逐步 unwrap，避免相差整周期时被误判为零。amplitude 为 $\sqrt{a_n^2+z_n^2}$；energy 使用各自的 invariant。

| Scheme | 终点 phase error (rad) | 最大 amplitude error | 最大 relative energy drift（相对首个记录值） |
|---|---:|---:|---:|
| LF | −0.97044 | $4.8\times10^{-15}$ | $6.8\times10^{-15}$ |
| MP | −1.92604 | $2.3\times10^{-15}$ | $3.8\times10^{-15}$ |

两种 scheme 均几乎保留了 amplitude 和 energy，MP 在这组参数上却比 LF 多落后约 0.956 rad。同样的结论可以用第五节的 frequency formula 独立计算。LF 在 $\nu=0.5$ 时，时间色散部分抵消空间色散；MP 的两个效应都使频率变小。

### 6.4 在真实距离上检查 numerical arrival

将 1D pulse 推进至 3300 s。在每一时间层对 $D$ 作 linear spatial interpolation，再在观测时刻作 linear temporal interpolation。对解析解与两个 numerical traces 使用相同 detector。下表的高度误差是分析窗中所有采样时刻相对 $f(D-ct)$ 的最大误差，单位 m。

| $h$ | LF 到时 / 高度误差 | MP 到时 / 高度误差 | 解析 pulse 到时 |
|---:|---|---|---|
| 2 km | 06:27 / 0.01141 | 06:27 / 0.01947 | 06:27 |
| 1 km | 06:27 / 0.00319 | 06:27 / 0.00567 | 06:27 |

加密后 trace 确有变化，但检测分钟与解析解一致。因此在指定 detector 与 pulse 下，12 min residual 已存在于连续模型；改善该 IBVP 的求解精度无法消除它。这里没有声称两个 scheme 在亚分钟尺度上的到时完全相同。

### 6.5 Matched cost–accuracy

同一 smooth test、同一 $T=0.375$、同一 $\nu=0.5$，目标 $\|e\|_\infty\le10^{-4}$，并依次试 $N=16,32,64,128$。在候选中取第一个达标配置。用 wall-clock time，含初始化与 MP factorization，排除数据读取；每个配置测七次取 median。

| Scheme | 首个达标 $N$ | 时间步数 | 实际误差 | 本次运行 median |
|---|---:|---:|---:|---:|
| LF | 64 | 48 | $8.196\times10^{-5}$ | 0.63 ms |
| MP | 128 | 96 | $4.098\times10^{-5}$ | 1.55 ms |

比较结论限定在这组 smooth data、网格候选、实现和误差目标。计时会随机器波动。在相同目标下，同时报告实际误差与工作量，才能区分“每步贵”和“需要更多步”。

## 七、报告组织、来源与独立检查

**正文顺序。** Problem statement 放第一节七问以及 Q1；Data and detector 放第二节的 NOAA 记录与处理；Model 放第三节；Methods and analysis 放第四、五节；Verification and cost 放第六节；Results and limitations 回到三个研究问题，并报告 signed residual。图表建议直接使用原 UTC 横轴和 m 纵轴画 observed/model station trace，标出窗口、阈值和两次 arrival；另以 log–log axes 展示两组独立 refinement，或画逐周期 unwrapped phase error。幅值随时间看似合理，不能代替定量对照。

**Q0 → Q1 → Q2（本例的论证记录）。** Q0：“一维模型能解释海啸到时吗？” 缺少对象和精度标准。Q1：指定 21418、源时间、路径、水深 proxy 与 ±3 min 容差，形成可反驳的单站 test。Q2：发现早期压力异常，且 sampling phase 会改变首次持续越阈，故把结论进一步限定为“06:00–06:40 UTC 窗内首次持续正向异常”。这是回顾性的细化；窗口选择与确认规则应随结果一起披露。下一项最有判别力的实验是：从独立 bathymetry 沿同一路径提取 $H(s)$，保持有效源、detector 和 station 不变，用 $\int ds/\sqrt{gH(s)}$ 替换 $D/c$，检查那 12 min 差异能缩小多少。第二个独立测站可进一步检验某一路径的 fitted speed 能否 transfer。

**资料与出处。**

- NOAA/NCEI，*March 11, 2011 DART® Data*，事件与坐标、DART 21418 深度、文件格式、单位与潮汐处理说明。数据页未列单独的文件版本或专属 licence，引用 NOAA/NCEI 并保留该页的 disclaimer 与来源信息。访问日期 2026-11-30。[事件与站点表](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html) · [NOAA NGDC disclaimers](https://www.ngdc.noaa.gov/ngdcinfo/privacy.html)
- 文件为 NOAA 的 March 1–20 事件序列，使用 2011-03-11 UTC 的基线与分析时窗。读取年月日、时分秒和第 10 列；采用 agency 已换算的 m water column，无需再乘压力换算常数。原序列 cadence 有变化；仅对所用分析窗验证 60 s 等距。代码缓存原文件、校验 SHA-256；文件变化时停止。对分析窗不填补数据，2 min 情景仅做抽样，不拟造缺测值。[21418 原始发布文件](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/dart21418_20110301to20110320_meter.txt)
- 课程文件：*real_world_problem_pack.pdf* pp. 1–2、3–4、7（gate、Topic 2、reflection）；*Project_3_Brief.pdf* pp. 1–4（evidence chain、分工、提交）；*problem_pack.pdf* 的 Wave equation 与 Non-negotiable evidence（standing wave、start-up、整步对齐与 phase）。*Lecture 5 supplementary.pdf* 提供 IBVP → discrete operator → separated error 的组织方式；*Tutorial 10 supplementary.pdf* 提供边界消元、semi-discrete system、modal stability 和残差验证的方法。本文重新对 wave operator 推导，热方程的 diffusion number 与衰减结论不能直接移用。

**Claim Audit 与团队材料。** 下面记录本文 AI 辅助推导与实现中可以复核的主张。队员应在提交时补入实际复算人、输出与 disposition，并附真实 AI log、peer challenge 和每位队员的 Individual Contribution Statement（ICS）。这些必须来自实际参与者。按 brief，Week 10 memo 存入团队仓库，Week 11 收集 peer challenge；正式提交物为带 appendices 的报告 PDF、含 README 和代码的 archive，以及 slides PDF。

| AI 辅助内容 | 独立于原主张的检查 | 本例证据与判断 |
|---|---|---|
| 05:46:23 为起点，检测为 06:15 | 对照 NOAA 事件页，直接检查 06:13–06:16 四行原值与 baseline | 算术支持 +720 s；仅限指定窗和规则 |
| 两法二阶 | 用 PDE exact solution 检空间，用 semidiscrete exact solution 检时间 | 四级误差各约缩小四倍 |
| MP 无 finite CFL，LF 有 CFL | 解析 spectrum 配合最高频实际运行 | $\nu=1.05$ 时 LF 失稳；有限个 MP 试验与证明一致 |
| energy 小漂移不能推出 phase 准确 | 比较积累相位与由 amplification angle 推出的预测 | 50 周期后两法均有可测 phase lag |
| 该站水深 proxy 未达到容差 | 先由 exact pulse 直接求到时，再独立做两种离散计算 | 解析与计算均得到 06:27，单站无法辨别几何、水深与源的各自贡献 |

## 八、单文件复现

在含本 README 的目录运行下列命令。需要 Python 3、NumPy、SciPy；本例使用 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。首次运行需要访问 NOAA，之后使用同目录的完整原始文件离线复算。脚本输出未舍入数值，UTC 秒数自当日 00:00 起算（例如 23220 对应 06:27）。运行时间与接近 machine precision 的数值可能因平台而异。

```bash
python -c "from pathlib import Path; s=Path('README.md').read_text(encoding='utf-8'); exec(s.rsplit('<!-- BEGIN RUN -->',1)[1].split(chr(96)*3+'python')[1].split(chr(96)*3)[0])"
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
    p = Path(name)
    if not p.exists():
        url = "https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/"+name
        p.write_bytes(urllib.request.urlopen(url,timeout=90).read())
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="137061048c0d92b459f9e4ce865193bddf063309841e1876070a63bf3a269333"
    a = np.loadtxt(p)
    a = a[(a[:,1]==2011)&(a[:,2]==3)&(a[:,3]==11)]
    t = a[:,4]*3600+a[:,5]*60+a[:,6]
    r = a[:,9]
    base = np.median(r[(t>=5*3600)&(t<5*3600+45*60)])
    print("baseline",base)
    def detect(s,y,b):
        ok = (y>=b)
        i = np.flatnonzero(ok[:-1]&ok[1:]&(np.diff(s)<=121))[0]
        return int(s[i])
    keep = (t>=21600)&(t<=24000)
    s,y=t[keep],r[keep]-base
    assert np.all(np.diff(s)==60)
    for b in (.05,.10,.20,.30,.50):
        print("threshold",b,str(dt.timedelta(seconds=detect(s,y,b))))
    for offset in (0,1):
        print("2 min",offset,detect(s[offset::2],y[offset::2],.10))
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
numerical()
record()
```
