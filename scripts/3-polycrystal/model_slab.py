"""Harrison kinetics for a periodic array of parallel grain-boundary slabs.

One half-period extends from the centre of a slab to the centre of a grain.
The specimen starts empty and a constant concentration is applied at x = 0.
Both models have unit solubility and use the same volume of lattice per period.
The co-dimensional model replaces the half-slab by an areal inventory sigma.
Exchange with the adjacent grain drives sigma towards (delta / 2) times the
lattice concentration. The benchmark uses rapid exchange and no segregation.

The observable is total uptake divided by that of a homogeneous lattice. Use the
Hart effective diffusivity for Type A, Whipple's constant-source solution
(1954, DOI 10.1080/14786441208561131) for Type B, and independent half-space
diffusion for Type C. The regime times follow Murch et al. (2011), slide 21.
"""

import dolfinx
import festim as F
import numpy as np
from mpi4py import MPI
from scipy.integrate import quad
from scipy.special import erfc

DELTA = 1e-9  # m
SPACING = 100 * DELTA
D_LATTICE = 1e-10  # m²/s
DIFFUSIVITY_RATIO = 1e3
EXCHANGE_VELOCITY = 40.0  # m/s
REGIME_LIMITS = {
    "C": (0.0, 0.1 * DELTA),
    "B": (5 * DELTA, 0.33 * SPACING),
    "A": (2.5 * SPACING, np.inf),
}
SWEEP_LENGTHS = np.unique(
    np.r_[
        np.geomspace(0.00625 * DELTA, 0.0175 * DELTA, 4),
        np.geomspace(0.025 * DELTA, 6 * SPACING, 31),
        REGIME_LIMITS["C"][1],
        REGIME_LIMITS["B"],
        REGIME_LIMITS["A"][0],
        np.geomspace(7.5 * SPACING, 15 * SPACING, 4),
    ]
)


def analytical_uptake(regime, length, ratio):
    """Integrated regime profiles relative to the homogeneous-lattice uptake."""
    fraction = DELTA / SPACING
    if regime == "A":
        return np.sqrt(1 + fraction * (ratio - 1))
    if regime == "C":
        return 1 + fraction * (np.sqrt(ratio) - 1)

    if ratio == 1:
        return 1.0

    beta = (ratio - 1) * DELTA / (2 * length)

    def excess(u):
        # Integrate Whipple's excess over depth and across both sides of
        # an isolated slab, then divide by the lattice uptake per period.
        # The substitution u = sqrt(Whipple's integration variable) absorbs
        # the inverse square root left after the depth integral.
        scale = 0.5 * np.sqrt((ratio - 1) / (ratio - u**2))
        z = scale * (u**2 - 1) / beta
        grain = (np.exp(-(z**2)) / np.sqrt(np.pi) - z * erfc(z)) / scale
        return fraction * erfc(z) + (2 * length / SPACING) * grain

    return 1 + quad(excess, 1, np.sqrt(ratio))[0]


def build(length, ratio, resolved, n_x=96, n_y=24, n_slab=4, n_steps=64):
    """Build a FESTIM model scaled by length and the corresponding observation time."""
    half_slab = DELTA / (2 * length)
    half_grain = (SPACING - DELTA) / (2 * length)
    # Use the fastest diffusion length to place the far end in every regime.
    penetration = np.sqrt(max(1.0, ratio))
    x = np.expm1(np.linspace(0, np.log1p(16 * penetration), n_x + 1))
    y_grain = 0.3 * np.expm1(np.linspace(0, np.log1p(half_grain / 0.3), n_y + 1))
    if resolved:
        y = np.r_[
            np.linspace(0, half_slab, n_slab, endpoint=False), half_slab + y_grain
        ]
    else:
        y = y_grain
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD, [[0, 0], [n_x, len(y) - 1]], [n_x, len(y) - 1]
    )
    coords = mesh.geometry.x
    coords[:, 0] = x[np.rint(coords[:, 0]).astype(int)]
    coords[:, 1] = y[np.rint(coords[:, 1]).astype(int)]
    lattice = F.VolumeSubdomain(
        id=1,
        material=F.Material(D_0=1.0, E_D=0.0),
        locator=lambda p: p[1] >= (half_slab if resolved else 0.0),
    )
    inlet = F.SurfaceSubdomain(id=3, locator=lambda p: p[0] == 0)
    gb_material = F.Material(D_0=ratio, E_D=0.0)
    settings = F.Settings(atol=1e-10, rtol=1e-10, final_time=1.0, stepsize=1 / n_steps)

    if resolved:
        boundary = F.VolumeSubdomain(
            id=2, material=gb_material, locator=lambda p: p[1] <= half_slab
        )
        c = F.Species("c", subdomains=[lattice, boundary])
        model = F.HydrogenTransportProblem(
            mesh=F.Mesh(mesh),
            species=[c],
            subdomains=[lattice, boundary, inlet],
            boundary_conditions=[
                F.FixedConcentrationBC(subdomain=inlet, species=c, value=1.0)
            ],
            exports=[
                F.TotalVolume(field=c, volume=lattice),
                F.TotalVolume(field=c, volume=boundary),
            ],
            settings=settings,
            temperature=500,
        )
    else:
        boundary = F.VolumeSubdomain(
            id=2, material=gb_material, dim=1, locator=lambda p: p[1] == 0
        )
        endpoint = F.SurfaceSubdomain(id=4, dim=0, locator=lambda p: p[0] == 0)
        c = F.Species("c", subdomains=[lattice])
        sigma = F.Species("sigma", subdomains=[boundary])
        fields = {"c": c, "s": sigma}
        exchange = EXCHANGE_VELOCITY * length / D_LATTICE

        def flux(c, s):
            # One grain face exchanges with the inventory of one half-slab.
            return exchange * (c - s / half_slab)

        model = F.HydrogenTransportProblemDiscontinuous(
            mesh=F.Mesh(mesh),
            species=[c, sigma],
            subdomains=[lattice, boundary, inlet, endpoint],
            sources=[
                F.ParticleSource(
                    volume=boundary,
                    species=sigma,
                    value=flux,
                    species_dependent_value=fields,
                )
            ],
            boundary_conditions=[
                F.FixedConcentrationBC(subdomain=inlet, species=c, value=1.0),
                F.FixedConcentrationBC(
                    subdomain=endpoint, species=sigma, value=half_slab
                ),
                F.ParticleFluxBC(
                    subdomain=boundary,
                    species=c,
                    value=lambda c, s: -flux(c, s),
                    species_dependent_value=fields,
                ),
            ],
            exports=[
                F.TotalVolume(field=c, volume=lattice),
                F.TotalVolume(field=sigma, volume=boundary),
            ],
            settings=settings,
            temperature=500,
        )
    model.show_progress_bar = False
    return model


def simulate_uptake(length, ratio, resolved, **kwargs):
    model = build(length, ratio, resolved, **kwargs)
    model.initialise()
    model.run()
    # Half a period times the integrated unit-erfc profile, in the mesh units.
    lattice_uptake = SPACING / (length * np.sqrt(np.pi))
    return sum(export.data[-1] for export in model.exports) / lattice_uptake
