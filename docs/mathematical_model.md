# Mathematical model

## 1. Scope and geometry

We model small pressure perturbations in a stationary fluid in the rectangular box $B=(0,L_x)\times(0,L_y)$, with $x$ increasing rightward and $y$ upward. The 2D field represents an idealized configuration uniform along the third dimension. Coordinates and material properties use SI units.

Scenarios 01 and 02 use the entire box. Scenarios 03 and 04 exclude one closed rigid disk,

$$D=\{(x,y):(x-x_c)^2+(y-y_c)^2\le R^2\},\qquad \Omega=B\setminus D.$$

The disk represents the cross-section of a rigid cylinder. Its center is $(1350,750)$ m and its radius is $R=100$ m. In scenario 04 its lowest point is $y_c-R=650$ m, strictly above the interface at $y_I=600$ m. The disk lies entirely outside the outer sponge.

## 2. Governing equation

The fluid is inviscid and lossless in the physical interior. Its equilibrium density $\rho_0>0$ is uniform. The bulk modulus $K=\rho_0 c^2$ is constant in each material. With pressure perturbation $p$ and particle velocity $\mathbf v$, the interior equations are $\rho_0\dfrac{\partial \mathbf v}{\partial t}=-\nabla p$ and $\dfrac{\partial p}{\partial t}=-K\nabla\cdot\mathbf v$. Eliminating velocity and adding a damping term confined to the outer sponge gives

$$
\boxed{\frac{\partial^2 p}{\partial t^2}+2\sigma(x,y)\frac{\partial p}{\partial t}=c(x,y)^2\nabla^2 p.}
$$

Pressure is measured in Pa, sound speed in m/s and damping rate $\sigma$ in $\mathrm{s}^{-1}$. All acoustic energy enters through the initial condition.

## 3. Localized initial pressure

Let $r=\sqrt{(x-x_p)^2+(y-y_p)^2}$ be the distance to the pulse center. All four scenarios start with the same compact radial profile and zero particle velocity, giving

$$
p(x,y,0)=
\begin{cases}
P_0\cos^4\!\left(\dfrac{\pi r}{2a}\right),& r<a,\\
0,& r\ge a,
\end{cases}
\qquad \frac{\partial p}{\partial t}(x,y,0)=0.
$$

Here $(x_p,y_p)=(850,750)$ m, $a=80$ m and $P_0=1$ Pa is the peak of the continuous profile. The pressure tapers to zero at its outer radius. The entire support lies in fluid outside the sponge and, in the layered cases, strictly above the interface. Keep the radius and amplitude fixed in physical units under grid refinement.

## 4. Material interfaces

In the two-layer scenarios, $c=c_{\rm lower}$ for $y<y_I$ and $c=c_{\rm upper}$ for $y\ge y_I$. At the interface, pressure and normal fluid velocity are continuous. With constant density and consistent initial conditions, the corresponding pressure transmission conditions are

$$
[p]=0,\qquad \left[\frac{\partial p}{\partial n}\right]=0,
$$

where the same normal orientation is used on both sides. At normal incidence from material 1 into material 2, the plane-wave pressure coefficients are

$$
R_p=\frac{Z_2-Z_1}{Z_2+Z_1},\qquad T_p=\frac{2Z_2}{Z_2+Z_1},\qquad Z_i=\rho_0c_i.
$$

For propagation from 1500 to 2500 m/s, $R_p=0.25$ and $T_p=1.25$. These are plane-wave pressure-amplitude coefficients, not energy fractions or the raw amplitude ratio of two receiver traces from the radial pulse. Oblique incidence follows Snell's law $\sin\theta_1/c_1=\sin\theta_2/c_2$ with angles measured from the interface normal. Reflection and refraction arise from the equation and its interface conditions; no explicit reflection rule is added to the time step.

## 5. Perfectly rigid circle

At a stationary sound-hard boundary the normal particle velocity is zero. The momentum equation gives the homogeneous Neumann condition for the total acoustic pressure:

$$\boxed{\frac{\partial p}{\partial n}=0\quad\text{on }\partial D.}$$

For a normally incident plane wave at an ideal rigid flat wall, the pressure reflection coefficient is $+1$. Pressure at a rigid wall is not generally zero. Imposing $p=0$ would model a sound-soft boundary instead. There is no pressure evolution inside an obstacle and no transmitted acoustic field through it. Waves diffract around the obstacle and interfere with scattered and reflected waves in the surrounding fluid. The finite-difference implementation approximates the curved boundary by a staircase of impermeable cell faces.

## 6. Absorbing outer boundary treatment

Use a quadratic sponge rather than a perfectly matched layer (PML). For $d_x=\min(x,L_x-x)$ and $d_y=\min(y,L_y-y)$, width $w$ and edge damping $\sigma_{\max}$, define

$$\sigma(x,y)=\sigma_{\max}\left[\max(0,1-d_x/w)^2+\max(0,1-d_y/w)^2\right].$$

The rate at a corner can approach $2\sigma_{\max}$. Set a homogeneous Neumann condition at the *outermost* box boundary. Outgoing waves should be attenuated before reaching it; residual reflections are possible from the sponge and outer closure. This is an approximate absorbing treatment, not an exact nonreflecting boundary or a physical attenuation model. Verify its effectiveness numerically.

The current four scenario configurations use $w=410$ m and $\sigma_{\max}=180$ s$^{-1}$. This width was selected after the scenario-01 first-return test reached 21.71 dB attenuation; see [experiments.md](experiments.md). The sponge remains an approximate boundary treatment.

## 7. Energy and interpretation

For the source-free continuous model, a useful quadratic wave-equation energy is

$$\mathcal E=\frac12\int_\Omega\left(c^{-2}p_t^2+|\nabla p|^2\right)dA.$$

With the stated rigid and outer conditions, integration by parts yields

$$\frac{d\mathcal E}{dt}=-2\int_\Omega\sigma c^{-2}p_t^2\,dA.$$

This is a mathematical energy diagnostic (not the physical acoustic energy in joules). In source-free undamped calculations it is conserved continuously; with a sponge it is nonincreasing continuously. Use the discrete diagnostic in [numerical_method.md](numerical_method.md) rather than requiring exact conservation of arbitrary sampled approximations.

## Implementation status

The baseline model builder implements the pulse, homogeneous/layered speed map, stair-step disk mask and quadratic sponge. Pressure is defined only in fluid cells. The scenario-04 movie uses the discrete mask from this model. [Simulation and rendering](experiments.md#6-scenario-04---layered-medium-with-one-rigid-circle)

## References

- [Devito: Introduction to seismic modelling](https://www.devitoproject.org/examples/seismic/tutorials/01_modelling.html) — constant-density acoustic equation and sponge concept.
- [University of Bath: Some notes on acoustics](https://staff.bath.ac.uk/ensmjc/Notes/acoustics.pdf) — acoustic reflection and sound-hard boundaries.
- [Scattering boundary conditions](https://cloud.r-project.org/web/packages/acousticTS/vignettes/boundary_conditions.html) — rigid, soft and penetrable boundary distinctions.
