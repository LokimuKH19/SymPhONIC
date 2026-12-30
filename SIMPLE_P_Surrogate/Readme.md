# High-Frequency band pass argumented Operator Learning 

> If you are the reviewer of the papar "Frequency-Selective Spectral and Local High-Pass Enhancement for Physics-Informed Neural Operators in Nonlinear Flow-Field Reconstruction", please download the `./OtherPDEs` and `./AblationExperiment` for reproduction and data check.

In this filefolder, several experiments using various structures of PINN solving Lid-driven cavity flow problem at `Re=100` is conducted. From the final result it's obvious that applying hard constraints in the forward functions of PINN to encode boundary conditions as many as we can would appear to significantly improve the network performance especially in the cases without data supervision.

## Contents
- `PINN_Coupled_uvp.py`: PINN which takes `u,v,p` as output, trained by original Navier-Stokes equations;
- `PINN_VelocityOnly.py`: PINN which limits the output dimension with only `u, v`, with minimal energy functional training objective (weak solution), additionaly integrating the strong formation of vorticity, continuity, pressure Possion equations.
- `simple_traditional.py`: Very old-school SIMPLE algorithm, but a vectorized, paralleled one. Jacobian iteration is introduced to solve pressure modification equation instead of the conventional direct solution of a linear dynamic system which requires an $O(n^2)$ process to obtain the inversed, large-scaled matrix.
- `NeuroOperators.py`: Toolbox for operator learning methods `FNO,CNO,CFNO`. See [`../WhyWeakFNO`](../WhyWeakFNO) for more details. We also added 
- `CFNO_VelocityOnly.py`: the old version of CFNO.
- `CFNO_Coupled_uvp.py` : The opeator learning version of the related PINN programs, act as the main program of this filefolder.

## Update on Apr. 20th
- `simple_operator.py`: Uses the CFNO operator learning as the solver of pressure correlation equation to avoid complicated Krylov subspace based methods (BiCG, GMRES, etc.). Basic targets are generally satisfied. However, the issue of trivial solution has not been completely fixed yet.

## Update on May. 23th
- We fully upgraded the `NeuroOperators.py` and proposed 2 independent training strategies in the main program `CFNO_VelocityOnly.py`, assessed the influence of High frequency branches on the training performance.
- Added a comparison showing the importance of using hardconstraints, taking conventional PINNs as examples:

![PINNCompare](./PINN_Comparison.png)

------
# Phased Conclusions
We found that explicitly incorporating high-frequency branches into neural operators is highly effective for representing nonlinear PDE solutions. In this study, we compared the original Fourier Neural Operator (FNO), a Chebyshev-Fourier Neural Operator (CFNO), in which each layer combines Fourier and Chebyshev spectral operators, and their high-frequency enhanced counterparts, denoted as HF-FNO and HF-CFNO.

## Notations

### Neural Operator Structure

Let $x \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ be the input field. The network first lifts it to a hidden feature field:

```math
v_0 = Q(x), \qquad v_0 \in \mathbb{R}^{B \times d \times H \times W}.
```

Here $Q$ is a pointwise linear lifting layer, and $d$ is the network width. The final projection is:

```math
\hat{u} = P(v_L).
```

Here $P$ is a pointwise MLP, and $L$ is the network depth.

For high-frequency models, Fourier coordinate features are first concatenated:

```math
x_\gamma = [x, \gamma(y,z)].
```

The Fourier feature embedding is:

```math
\gamma(y,z) =
\left[
    \sin(2\pi k y), \cos(2\pi k y),
    \sin(2\pi k z), \cos(2\pi k z)
\right]_{k \in \mathcal{B}},
\qquad \mathcal{B} = \{1,2,4,8\}.
```

### 1. FNO

The FNO layer uses a low-mode Fourier spectral operator plus a pointwise residual convolution:

```math
v_{\ell+1}
=
\mathcal{K}_F^{(m)}(v_\ell)
+
W_\ell v_\ell.
```

The low-mode Fourier spectral operator is:

```math
\mathcal{K}_F^{(m)}(v)
=
\mathcal{F}^{-1}
\left[
    \mathbf{1}_{|k|\le m}
    A_\ell(k)
    \mathcal{F}(v)(k)
\right].
```

Here $\mathcal{F}$ is the 2D FFT, $m$ is the retained Fourier mode number, $A_\ell(k)$ is a learnable complex-valued spectral weight, and $W_\ell$ is a $1\times1$ convolution.

The full FNO can be written as:

```math
\hat{u}_{\text{FNO}}
=
P \circ
\prod_{\ell=0}^{L-1}
\left(
    \mathcal{K}_F^{(m)} + W_\ell
\right)
\circ Q(x).
```

### 2. CFNO

CFNO replaces each pure Fourier spectral block with a mixed Fourier-Chebyshev block. The Chebyshev/DCT spectral operator is:

```math
\mathcal{K}_C^{(p,q)}(v)
=
\mathcal{C}^{-1}
\left[
    \mathbf{1}_{i \le p,\, j \le q}
    B_\ell(i,j)
    \mathcal{C}(v)(i,j)
\right].
```

Here $\mathcal{C}$ is the 2D DCT/Chebyshev transform, $(p,q)$ are the retained Chebyshev modes, and $B_\ell(i,j)$ is a learnable real-valued Chebyshev spectral weight.

The CFNO block is:

```math
\mathcal{K}_{CF}(v)
=
\alpha_\ell \mathcal{K}_F^{(m)}(v)
+
(1-\alpha_\ell)\mathcal{K}_C^{(p,q)}(v)
+
\mathcal{W}_{f,\ell}
\left[
    \mathcal{K}_F^{(m)}(v),
    \mathcal{K}_C^{(p,q)}(v)
\right],
```

where:

```math
\alpha_\ell = \sigma(a_\ell).
```

Here $\alpha_\ell$ is a learnable Fourier-Chebyshev mixing coefficient, and $\mathcal{W}_{f,\ell}$ is a $1\times1$ fusion convolution.

The layer update is:

```math
v_{\ell+1}
=
\mathcal{K}_{CF}(v_\ell)
+
W_\ell v_\ell.
```

The full CFNO is:

```math
\hat{u}_{\text{CFNO}}
=
P \circ
\prod_{\ell=0}^{L-1}
\left(
    \mathcal{K}_{CF} + W_\ell
\right)
\circ Q(x).
```

### 3. HF-FNO

HF-FNO keeps the FNO low-frequency backbone but adds an explicit high-frequency correction path. The high-frequency branch is composed of two parts:

```math
\mathcal{K}_{HF}(v)
=
\mathcal{K}_{MB}(v)
+
\mathcal{K}_{LH}(v).
```

The multi-band Fourier operator is:

```math
\mathcal{K}_{MB}(v)
=
\mathcal{F}^{-1}
\left[
    A_{\text{low}}(k)\mathcal{F}(v)(k),
    \quad k \in \Omega_{\text{low}}
\right]
+
\mathcal{F}^{-1}
\left[
    A_{\text{high}}(k)\mathcal{F}(v)(k),
    \quad k \in \Omega_{\text{high}}
\right].
```

The low-frequency region is:

```math
\Omega_{\text{low}}
=
\{
    |k_\theta| \le m,\,
    |k_z| \le m
\}.
```

Here $\Omega_{\text{high}}$ is the selected high- $z$ band.

The local high-pass operator is:

```math
\mathcal{K}_{LH}(v)
=
M_\ell
\sigma
\left(
    P_\ell
    \left[
        D_\ell
        \left(
            v - \mathcal{A}(v)
        \right)
    \right]
\right).
```

Here $\mathcal{A}$ is local average pooling, $v-\mathcal{A}(v)$ is the local high-pass residual, $D_\ell$ is a depthwise convolution, and $P_\ell$ and $M_\ell$ are pointwise $1\times1$ convolutions.

The HF-FNO block is:

```math
\mathcal{H}_F(v)
=
\mathcal{K}_F^{(m)}(v)
+
g_\ell
\left[
    \mathcal{K}_{MB}(v)
    +
    \mathcal{K}_{LH}(v)
\right]
+
\mathcal{W}_{h,\ell}
\left[
    \mathcal{K}_F^{(m)}(v),
    \mathcal{K}_{MB}(v),
    \mathcal{K}_{LH}(v)
\right],
```

where:

```math
g_\ell = \sigma(\eta_\ell).
```

Here $g_\ell$ is a learnable scalar high-frequency gate.

The layer update is:

```math
v_{\ell+1}
=
\mathrm{GELU}
\left(
    \mathcal{H}_F(v_\ell)
    +
    W_\ell v_\ell
\right).
```

The full HF-FNO is:

```math
\hat{u}_{\text{HF-FNO}}
=
P \circ
\prod_{\ell=0}^{L-1}
\mathrm{GELU}
\left(
    \mathcal{H}_F + W_\ell
\right)
\circ Q([x,\gamma]).
```

### 4. HF-CFNO

HF-CFNO uses the CFNO block as the low-frequency backbone and adds the same explicit high-frequency correction path.

The HF-CFNO block is:

```math
\mathcal{H}_{CF}(v)
=
\mathcal{K}_{CF}(v)
+
g_\ell
\left[
    \mathcal{K}_{MB}(v)
    +
    \mathcal{K}_{LH}(v)
\right]
+
\mathcal{W}_{h,\ell}
\left[
    \mathcal{K}_{CF}(v),
    \mathcal{K}_{MB}(v),
    \mathcal{K}_{LH}(v)
\right].
```

The layer update is:

```math
v_{\ell+1}
=
\mathrm{GELU}
\left(
    \mathcal{H}_{CF}(v_\ell)
    +
    W_\ell v_\ell
\right).
```

The full HF-CFNO is:

```math
\hat{u}_{\text{HF-CFNO}}
=
P \circ
\prod_{\ell=0}^{L-1}
\mathrm{GELU}
\left(
    \mathcal{H}_{CF} + W_\ell
\right)
\circ Q([x,\gamma]).
```

### Final Structure Comparison

| Network | Low-frequency backbone | Chebyshev branch | Multi-band high-frequency branch | Local high-pass branch | Fourier coordinate features |
| --- | --- | ---: | ---: | ---: | ---: |
| **FNO** | Fourier | No | No | No | No |
| **CFNO** | Fourier + Chebyshev | Yes | No | No | No |
| **HF-FNO** | Fourier | No | Yes | Yes | Yes |
| **HF-CFNO** | Fourier + Chebyshev | Yes | Yes | Yes | Yes |


## Numerical Results

### 1. Lid-Driven Cavity Flow Problem, Re=100
In this stage, all models were trained for 5000 epochs with the same hard constraints properly enforced. The results show that, regardless of the training formulation, including whether a stream-function representation is used, neural operators equipped with an explicit high-pass structure produce more physically reasonable solutions than their original counterparts. Typical results, as shown below:

![OLCompare](./OL_Comparison.png)

Notably, HF-FNO already shows a substantial improvement over CFNO. This indicates that the main performance gain does not primarily come from the Fourier-Chebyshev mixing itself, but from the explicit high-frequency correction mechanism. The CFNO backbone further improves boundary and non-periodic-direction compatibility, while the high-frequency branch provides the dominant contribution to nonlinear small-scale representation.

### 2. Application in Nuclear Thermal Hydraulic Design

Moreover, we also assessed each model in a practical engineering perspective. FNO, CFNO, HF-FNO and HF-CFNO were applied to estimate the flow field in the impeller of a main coolant pump in a lead-cooled fast reactor (LFR) at a certain speed and flow rate, where the high-frequency branches were set to `high_modes = 16`th order, other low frequency parts were `modes=8`th. To be fair, an additional FNO test is conducted at `modes=16`. By controlling the `width` of each layer (`depth=6` in all cases), all models were evaluated at a parametric scale around **1.5M**, and ran for 500 iteration at the same random seed. The results also suggest it's effective for Neural Operators introducing a individual HF gate to enhance the ability of representing highly non-linear target functions. For more details, please see in [500Epochs](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/tree/main/SurrogateModels/500EpochConvergenceTests).

## Explanations

The derivation below follows Eqs. (9)–(23) and Appendix A of *Frequency-Selective Spectral and Local High-Pass Enhancement for Physics-Informed Neural Operators in Nonlinear Flow-Field Reconstruction*. Consider one hidden field entering a kernel update. Which Fourier modes can the low-frequency branch act on directly? What changes when we add a spectral band or subtract a local average?

### 1. Scope and notation (A.1–A.7)

Write the three contributions to the kernel update as

```math
K v=\alpha K_L v+\beta_b K_B v+\beta_h K_H v.
```

Here $K_L$ is the backbone, $K_B$ the additional spectral bands and $K_H$ the local fluctuation branch. The scalar weights describe the simplified update in the paper. The preceding implementation also includes learned gates, channel fusion and a pointwise skip. In the notation above, the low part of $K_{MB}$ is grouped with the backbone and $K_B$ denotes only the added modes.

For the proof, take a bias-free, translation-invariant linear kernel on the unit torus $\mathbb T^d$. Use $v\in L^2(\mathbb T^d;\mathbb C^{d_v})$, $k\in\mathbb Z^d$ and $e_k(x)=\exp(2\pi i k\cdot x)$. Orthogonality and Parseval's identity give

```math
\widehat v(k)=\int_{\mathbb T^d}v(x)\overline{e_k(x)}\,dx,\qquad
v=\sum_k\widehat v(k)e_k,\qquad
\|v\|_{L^2}^2=\sum_k\|\widehat v(k)\|_2^2.
```

For an index set $\Lambda$, let

```math
\Pi_\Lambda v=\sum_{k\in\Lambda}\widehat v(k)e_k,\qquad
E_\Lambda(v)=\|\Pi_\Lambda v\|_{L^2}^2,\qquad
\Pi_{\Lambda^c}=I-\Pi_\Lambda.
```

The exact Fourier support statements below apply to the Fourier part of CFNO. A truncated cosine expansion satisfies the corresponding projection identity in its own basis. A Fourier mode outside a Fourier mask can still project onto retained cosine modes. Pointwise skips can transmit it, and nonlinearities can mix modes. These distinctions matter when interpreting a full network ablation.

### 2. Direct spectral support (A.8–A.16)

The truncated Fourier kernel has response

```math
\widehat{K_Lv}(k)=\mathbf 1_{\Lambda_L}(k)R_L(k)\widehat v(k).
```

**Claim.** Its range lies in the retained modal subspace. An additional disjoint band supplies a direct trainable response to a mode outside that subspace whenever the corresponding matrix acts nontrivially on the input channel vector.

**Proof.** The product of the complementary and retained masks is zero. Hence $\Pi_{\Lambda_L^c}K_L=0$. For $v=a e_k$ with $k\notin\Lambda_L$, orthogonality gives $K_Lv=0$. Now take $k\in\Lambda_B$, with $\Lambda_B\cap\Lambda_L=\varnothing$. Then

```math
(\alpha K_L+\beta_b K_B)(a e_k)
=\beta_b R_B(k)a\,e_k.
```

This is nonzero if $\beta_b\ne0$ and $R_B(k)a\ne0$. More generally, Parseval gives

```math
E_{\Lambda_B}(\alpha K_Lv)=0,\qquad
E_{\Lambda_B}((\alpha K_L+\beta_b K_B)v)
=|\beta_b|^2\sum_{k\in\Lambda_B}\|R_B(k)\widehat v(k)\|_2^2.
```

In two dimensions, take disjoint low and higher intervals $L_j,B_j$ on each axis. The added regions are $B_1\times L_2$, $L_1\times B_2$ and $B_1\times B_2$. The first two retain variations that are rapid along one coordinate and slow along the other. The last resolves short scales along both axes. A shared endpoint is assigned once. This construction expands the support of the multiplier. Its energy still depends on the input and the learned weights.

### 3. Response of the local branch (A.17–A.25)

Let $S_\rho v=s_\rho*v$, where $s_\rho$ is nonnegative with unit integral. Apply a learned convolution $h$ to the local fluctuation. With $R_H(k)=\widehat h(k)$, the convolution theorem gives

```math
K_Hv=h*(I-S_\rho)v,\qquad
\widehat{K_Hv}(k)=R_H(k)(1-\widehat s_\rho(k))\widehat v(k).
```

A constant is removed because $\widehat s_\rho(0)=1$. For a pure mode the output is $R_H(k)(1-\widehat s_\rho(k))a e_k$. Squaring its channel norm and summing yields

```math
E_\Lambda(\beta_h K_Hv)
=|\beta_h|^2\sum_{k\in\Lambda}
|1-\widehat s_\rho(k)|^2\|R_H(k)\widehat v(k)\|_2^2.
```

A pointwise channel map alone has the same matrix at every mode. Applied after mean subtraction, it acts on a scale-selective input. The subtraction supplies spatial selectivity even for a $1\times1$ map. The spectral backbone supplies long-range information that this residual attenuates.

### 4. Theorem A.1 and proof (A.26–A.34)

Take $0<\rho\le 1/2$ and the normalized periodic box $s_\rho=(2\rho)^{-d}\mathbf 1_{[-\rho,\rho]^d}$. For fixed dimension,

```math
1-\widehat s_\rho(k)
=\frac{2\pi^2}{3}\rho^2\|k\|_2^2
+O(\rho^4\|k\|_2^4)
\quad\text{as }\rho\|k\|_2\to0,
```

and for $k\ne0$,

```math
|\widehat s_\rho(k)|\le
\min\left(1,\frac{1}{2\pi\rho\|k\|_\infty}\right).
```

**Proof.** Substituting $e_k(x-y)=e_k(x)e^{-2\pi i k\cdot y}$ into the box average separates the coordinates. Define $\operatorname{sinc}(t)=\sin(t)/t$ with value one at zero. Then

```math
\frac{S_\rho e_k(x)}{e_k(x)}
=\prod_{j=1}^d\frac{1}{2\rho}\int_{-\rho}^{\rho}
 e^{-2\pi i k_j y}\,dy
=\prod_{j=1}^d\operatorname{sinc}(2\pi\rho k_j)
=\widehat s_\rho(k).
```

Use $\operatorname{sinc}(t)=1-t^2/6+O(t^4)$. The quadratic terms sum to $-(2\pi\rho)^2\sum_j k_j^2/6$. Products of two quadratic terms are fourth order, proving the first estimate. For the second, choose $j_*$ with $|k_{j_*}|=\|k\|_\infty$. Bound every other factor by one and use $|\sin t|\le\min(|t|,1)$ on the remaining factor. This proves the bound.

The residual is quadratic near zero and approaches unit gain as $\rho\|k\|_\infty$ grows. The transition thus scales as $\|k\|\sim\rho^{-1}$ for a fixed direction and response criterion. A box has sidelobes, so a single sharp cutoff would misrepresent its response. Along a coordinate axis the continuous first zero of the average lies at $1/(2\rho)$, which may fall between sampled modes.

### 5. From the proof to the pump experiment

On a periodic grid with $N$ samples and integer radius $r$, summing the geometric series gives the one-dimensional averaging factor

```math
A_r(k)=\frac{1}{2r+1}\sum_{j=-r}^{r}e^{-2\pi i kj/N}
=\frac{\sin((2r+1)\pi k/N)}{(2r+1)\sin(\pi k/N)}.
```

Use the limiting value one at multiples of $N$. Tensor products give the periodic multidimensional result. The pump implementation pads the circumferential coordinate periodically and replicates the axial boundary. The periodic formula describes the interior stencil along the axial direction. Boundary rows use different weights.

The [December experiment](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/blob/main/SurrogateModels/Readme.md) tests where the local branch should spend its parameters. Variant A uses two dilations of a depthwise $3\times3$ filter on the fluctuation. Variant B shares a channel mapping across two inputs. Before the learned mapping these satisfy the exact identity

```math
(I-S_{r_1})v+(S_{r_1}-S_{r_2})v=(I-S_{r_2})v,\qquad r_1<r_2.
```

AB combines both constructions. The identity explains which scales are supplied to the learned map. Separate nonlinear mappings and learned mixing can change the sum. The comparison uses held-out rankings for head, whole-rotor efficiency and characteristic speed, followed by relative errors. Theorem A.1 establishes a filter response. The ranking experiment tests whether that response is useful for blade design.
