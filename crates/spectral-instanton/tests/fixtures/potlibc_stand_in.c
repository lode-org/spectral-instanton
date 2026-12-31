/* A stand-in for libpotlibc.so with small surfaces of known answers and of known
 * faults. It repeats the declarations of potlibc.h that spectral-instanton
 * calls. LATER_VERSION adds the calls that potlibc has only after version
 * 0.2.2. */
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *surface_id;
    size_t atom_count;
    const int *atomic_numbers;
    const double *reference_geometry;
    const char *atom_ordering;
    const char *length_unit;
    const char *energy_unit;
    const char *force_unit;
    uint32_t capabilities;
} potlibc_metadata;

typedef struct {
    const char *label;
    const char *description;
    int atomic_number;
    int kind;
    double mass;
    int mass_source;
    const char *mass_reference;
} potlibc_atom;

typedef struct {
    int charge;
    int charge_source;
    const char *charge_reference;
    int multiplicity;
    const char *multiplicity_reference;
} potlibc_electronic_state;

typedef struct {
    int source;
    const double *coordinates;
    const char *description;
    const char *reference;
} potlibc_reference_geometry;

enum { SUCCESS = 0, SURFACE_UNAVAILABLE = 3, NONFINITE_RESULT = 9, ATOM_COUNT_REQUIRED = 11 };

typedef struct {
    const char *id;
    size_t atoms;
    int numbers[4];
} surface;

/* Every surface with one atom is the barrier with a fault. */
static const surface surfaces[] = {
    {"barrier", 1, {1}},     {"stops", 1, {1}},      {"crashes", 1, {1}},
    {"not-finite", 1, {1}},  {"zero", 1, {1}},       {"no-energy", 1, {1}},
    {"water", 3, {8, 1, 1}}, {"methyl", 2, {0, 1}},  {"h3plusuno", 3, {1, 1, 1}},
    {"any-size", 0, {0}},    {"no-charge", 1, {1}},   {"turn", 4, {1, 6, 8, 1}},
    {"free-pair", 2, {1, 1}}, {"three-states", 2, {0, 1}},
    {"tight-bend", 3, {6, 8, 16}}, {"wide-bend", 3, {6, 8, 16}},
    {"two-wells", 3, {6, 8, 16}}, {"flat-reactant", 3, {6, 8, 16}},
    {"soft-reactant", 3, {6, 8, 16}},
    {"almost-straight", 3, {6, 8, 16}}, {"lower-well", 3, {6, 8, 16}},
    {"softens", 1, {1}},
    {"stiff-saddle", 1, {1}},
    {"creased-saddle", 1, {1}},
    {"second-valley", 1, {1}},
    {"walled", 1, {1}},
    {"walled-beside-soft", 1, {1}},
    {"walled-beside-softer", 1, {1}},
    {"walled-beside-two", 2, {1, 1}},
    {"walled-creased", 1, {1}},
    {"walled-beside-loose", 1, {1}},
    {"walled-beside-falling", 1, {1}},
    {"rotor", 1, {1}},
    {"stepped-saddle", 1, {1}},
    {"dropped-saddle", 1, {1}},
    {"bonded-saddle", 1, {1}},
    {"short-bend", 3, {6, 8, 16}},
    {"creased-turn", 4, {1, 6, 8, 1}},
    {"stepped-turn", 4, {1, 6, 8, 1}},
    {"noisy", 1, {1}},
    {"noisier", 1, {1}},
    {"ripples", 1, {1}},
};

/* sech^2 barrier of mass 1 u with opacity 12 at its crossover of 300 K, and two
 * harmonic directions across it. */
static const double kelvin = 3.1668115634556e-6;
static const double mass = 1822.888486209;
static const double across = 0.05;

/* The slope of "creased-turn" along the axis falls by this much, in hartree/bohr, where the axis is
 * 4.6 bohr long, just past the turning points of its orbits. */
static const double slope_jump = 3e-3;

/* The energy of "stepped-turn", and not its force, falls by this much, in hartree, where the
 * hydrogens are less than a quarter turn from each other. */
static const double energy_step = 9e-5;

static int is(const surface *s, const char *id)
{
    return strcmp(s->id, id) == 0;
}

static int is_stiff_saddle(const surface *s)
{
    return is(s, "stiff-saddle") || is(s, "creased-saddle") || is(s, "second-valley")
           || is(s, "stepped-saddle") || is(s, "dropped-saddle") || is(s, "bonded-saddle");
}

static int turns(const surface *s)
{
    return is(s, "turn") || is(s, "creased-turn") || is(s, "stepped-turn");
}

/* Three atoms in a row with two states. "short-bend" is "tight-bend" without energies where the
 * second bond is longer than at rest by about half its thermal width at 600 K. */
static int bends(const surface *s)
{
    return is(s, "tight-bend") || is(s, "wide-bend") || is(s, "short-bend") || is(s, "two-wells") ||
           is(s, "flat-reactant") || is(s, "soft-reactant") || is(s, "almost-straight") ||
           is(s, "lower-well");
}

/* The force on the first of two atoms on a spring that nothing else holds. */
static void spring(const double *between, double *pull)
{
    for (int k = 0; k < 3; ++k) {
        pull[k] = across * (between[3 + k] - between[k]);
        pull[3 + k] = -pull[k];
    }
}

static double height(void)
{
    return 12.0 * kelvin * 300.0;
}

static double width(void)
{
    double omega = 2.0 * acos(-1.0) * kelvin * 300.0;
    return sqrt(2.0 * height() / mass) / omega;
}

int potlibc_create(const char *id, const surface **handle)
{
    printf("a banner on standard output\n");
    fflush(stdout);
    for (size_t i = 0; i < sizeof(surfaces) / sizeof(surfaces[0]); ++i) {
        if (is(&surfaces[i], id)) {
            *handle = &surfaces[i];
            return surfaces[i].atoms == 0 ? ATOM_COUNT_REQUIRED : SUCCESS;
        }
    }
    return SURFACE_UNAVAILABLE;
}

int potlibc_create_sized(const char *id, size_t atoms, const surface **handle)
{
    static surface sized = {"any-size", 0, {13, 13, 13}};
    (void)id;
    sized.atoms = atoms;
    *handle = &sized;
    return SUCCESS;
}

int potlibc_get_metadata(const surface *s, potlibc_metadata *m)
{
    static const double origin[12] = {0.0};
    *m = (potlibc_metadata){s->id,  s->atoms, s->numbers, origin, "", "bohr",
                            "hartree", "hartree/bohr", is(s, "three-states") || bends(s) ? 23 : 7};
    return SUCCESS;
}

static double complex apart(const double complex *x, int i, int j);

#ifdef LATER_VERSION
/* The states of "three-states" along the first bond, and in both the same second bond and the
 * same energy of the bend. With u = 1 - cos(angle) it is 0.003 u and a wall of u^2, so both
 * surfaces have the same harmonic bend. The product of "two-wells" is a second spring in place
 * of the line, and its bend is stiff. "flat-reactant" and "soft-reactant" are "two-wells" with
 * another bend at the reactant. That of "almost-straight" has its minimum at u = 0.01, 8 degrees
 * off the line. The reactant of "lower-well" has a second well at a longer first bond, 0.0309
 * hartree below the first, and the lowest crossing is above that one. The last value is the
 * coupling. */
static void bend_energies(const surface *s, const double complex *x, double complex *values)
{
    double wall = is(s, "tight-bend") || is(s, "short-bend") ? 0.08 : 0.02;
    double complex a = apart(x, 0, 1), b = apart(x, 1, 2), dot = 0.0;
    for (int k = 0; k < 3; ++k) {
        dot += (x[3 + k] - x[k]) * (x[6 + k] - x[3 + k]);
    }
    double complex u = 1.0 - dot / (a * b), s1 = a - 2.5;
    double complex both = 0.2 * (b - 2.0) * (b - 2.0) + 0.003 * u + wall * u * u;
    values[0] = 0.17 * s1 * s1 + both;
    values[1] = 0.0575 - 0.06 * s1 + both;
    if (is(s, "two-wells")) {
        values[0] += 0.06 * u;
        values[1] = 0.019 + 0.17 * (s1 - 0.7) * (s1 - 0.7) + both + 0.06 * u;
    }
    if (is(s, "flat-reactant") || is(s, "soft-reactant")) {
        values[1] = 0.019 + 0.17 * (s1 - 0.7) * (s1 - 0.7) + both + 0.06 * u;
        values[0] -= is(s, "flat-reactant") ? 0.00299 * u : 0.0;
    }
    if (is(s, "almost-straight")) {
        values[0] = 0.17 * s1 * s1 + 0.2 * (b - 2.0) * (b - 2.0) + 0.5 * (u - 0.01) * (u - 0.01);
        values[1] = 0.019 + 0.17 * (s1 - 0.7) * (s1 - 0.7) + both + 0.06 * u;
    }
    if (is(s, "lower-well")) {
        double complex d = s1 + 0.2;
        values[0] = (0.17 - 0.5 * d + 0.3 * d * d) * d * d + both + 0.06 * u;
        values[1] = 0.03 + 0.17 * (d - 1.6) * (d - 1.6) + both + 0.06 * u;
    }
    values[2] = 2e-4 * (1.0 + u);
}

static int evaluate_bend(const surface *s, const double *x, double *states, double *coupling,
                         double *states_gradient, double *coupling_gradient)
{
    double complex z[9], values[3];
    for (int i = 0; i < 9; ++i) {
        z[i] = x[i];
    }
    if (is(s, "short-bend") && creal(apart(z, 1, 2)) > 2.03) {
        return NONFINITE_RESULT;
    }
    bend_energies(s, z, values);
    states[0] = creal(values[0]);
    states[1] = creal(values[1]);
    coupling[0] = creal(values[2]);
    if (!states_gradient) {
        return SUCCESS;
    }
    for (int i = 0; i < 9; ++i) {
        z[i] = x[i] + 1e-30 * I;
        bend_energies(s, z, values);
        z[i] = x[i];
        states_gradient[i] = cimag(values[0]) / 1e-30;
        states_gradient[9 + i] = cimag(values[1]) / 1e-30;
        coupling_gradient[i] = cimag(values[2]) / 1e-30;
    }
    return SUCCESS;
}

int potlibc_get_atom(const surface *s, size_t i, potlibc_atom *atom)
{
    if (is(s, "three-states") && i == 0) {
        *atom = (potlibc_atom){"M*", "model metal atom", 0, 2, NAN, 3, ""};
    } else if (s->numbers[i] == 0) {
        *atom = (potlibc_atom){"C*", "methyl group", 0, 1, 15.0, 1, ""};
    } else {
        *atom = (potlibc_atom){"", "", s->numbers[i], 0, NAN, 0, ""};
    }
    return SUCCESS;
}

int potlibc_get_electronic_state(const surface *s, potlibc_electronic_state *state)
{
    if (is(s, "no-charge")) {
        *state = (potlibc_electronic_state){INT_MIN, 0, "the deposit states none", 0, ""};
    } else if (is(s, "h3plusuno")) {
        *state = (potlibc_electronic_state){1, 1, "H3plus", 0, ""};
    } else {
        *state = (potlibc_electronic_state){0, 2, "the formula", 0, ""};
    }
    return SUCCESS;
}

int potlibc_get_reference_geometry(const surface *s, potlibc_reference_geometry *geometry)
{
    static const double top[3] = {0.0, 0.0, 0.0};
    static const double side[3] = {0.1, 0.0, 0.0};
    static const double pair[6] = {0.0};
    if (is(s, "barrier")) {
        *geometry = (potlibc_reference_geometry){1, top, "top of the barrier", "b.f"};
    } else if (is(s, "stops")) {
        *geometry = (potlibc_reference_geometry){2, side, "test input", "s.f"};
    } else if (is(s, "free-pair")) {
        *geometry = (potlibc_reference_geometry){1, pair, "spring at rest", "p.f"};
    } else {
        *geometry = (potlibc_reference_geometry){0, NULL, "", ""};
    }
    return SUCCESS;
}

int potlibc_get_diabatic_state_count(const surface *s, size_t *states)
{
    *states = is(s, "three-states") ? 3 : bends(s) ? 2 : 0;
    return SUCCESS;
}

/* States of the distance r of two atoms. The first is a spring at rest at 2.5 bohr, the third
 * falls along a line, and their coupling grows with r. The second is far above both. */
static int evaluate_states(const surface *s, const double *x, double *states, double *coupling,
                           double *states_gradient, double *coupling_gradient)
{
    double r = 0.0;
    if (bends(s)) {
        return evaluate_bend(s, x, states, coupling, states_gradient, coupling_gradient);
    }
    for (int k = 0; k < 3; ++k) {
        r += (x[3 + k] - x[k]) * (x[3 + k] - x[k]);
    }
    r = sqrt(r);
    double s1 = r - 2.5;
    double energies[3] = {0.17 * s1 * s1, 1.0 + 0.1 * r, 0.0575 - 0.06 * s1};
    double slopes[3] = {0.34 * s1, 0.1, -0.06};
    double couplings[3] = {0.5, 2e-4 * (1.0 + s1), 0.7};
    double coupling_slopes[3] = {0.0, 2e-4, 0.0};
    for (int i = 0; i < 3; ++i) {
        states[i] = energies[i];
        coupling[i] = couplings[i];
        if (!states_gradient) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            double along = (x[3 + k] - x[k]) / r;
            states_gradient[6 * i + k] = -slopes[i] * along;
            states_gradient[6 * i + 3 + k] = slopes[i] * along;
            coupling_gradient[6 * i + k] = -coupling_slopes[i] * along;
            coupling_gradient[6 * i + 3 + k] = coupling_slopes[i] * along;
        }
    }
    return SUCCESS;
}

/* Several geometries are asked for without gradients only. */
int potlibc_evaluate_diabatic_states(const surface *s, size_t count, const double *x, double *states,
                                     double *coupling, double *states_gradient,
                                     double *coupling_gradient)
{
    size_t d = 3 * s->atoms, n = bends(s) ? 2 : 3;
    for (size_t k = 0; k < count; ++k) {
        int status = evaluate_states(s, x + d * k, states + n * k, coupling + n * (n - 1) / 2 * k,
                                     states_gradient, coupling_gradient);
        if (status != SUCCESS) {
            return status;
        }
    }
    return SUCCESS;
}
#endif

static double complex apart(const double complex *x, int i, int j)
{
    double complex sum = 0.0;
    for (int k = 0; k < 3; ++k) {
        sum += (x[3 * j + k] - x[3 * i + k]) * (x[3 * j + k] - x[3 * i + k]);
    }
    return csqrt(sum);
}

/* Two atoms with one hydrogen each and a barrier along their distance. The turn
 * about it is hindered by 1e-3 hartree at the saddle and has its minimum on the
 * other side where the distance has changed. */
static double complex turn_energy(const double complex *x, double step)
{
    static const int pair[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
    static const double rest[4] = {1.9, 1.8, 0.0, 0.0}, spring[4] = {0.3, 0.3, 0.05, 0.05};
    double complex p[3], q[3], g[3], energy = 0.0, pq = 0.0, pp = 0.0, qq = 0.0;
    double complex pg = 0.0, qg = 0.0, gg = 0.0;
    for (int i = 0; i < 4; ++i) {
        /* The bonds stand upright on the axis of length 4. */
        double length = i < 2 ? rest[i] : sqrt(16.0 + rest[i - 2] * rest[i - 2]);
        double complex stretch = apart(x, pair[i][0], pair[i][1]) - length;
        energy += 0.5 * spring[i] * stretch * stretch;
    }
    for (int k = 0; k < 3; ++k) {
        p[k] = x[k] - x[3 + k];
        q[k] = x[9 + k] - x[6 + k];
        g[k] = x[6 + k] - x[3 + k];
        pq += p[k] * q[k];
        pp += p[k] * p[k];
        qq += q[k] * q[k];
        pg += p[k] * g[k];
        qg += q[k] * g[k];
        gg += g[k] * g[k];
    }
    double complex cosine = (pq - pg * qg / gg) /
                            csqrt((pp - pg * pg / gg) * (qq - qg * qg / gg));
    double complex s = (csqrt(gg) - 4.0) / 0.4, fall = 1.0 / (1.0 + s * s);
    energy -= creal(cosine) > 0.0 ? step : 0.0;
    return energy + 0.02 * fall * fall + 0.5e-3 * (1.0 - 3.0 * s * s * fall) * (1.0 + cosine);
}

/* Forces by a complex step, which leaves no error of its own. */
static double turn(const double *x, double slope, double step, double *force)
{
    double complex z[12];
    for (int i = 0; i < 12; ++i) {
        z[i] = x[i];
    }
    for (int i = 0; i < 12; ++i) {
        z[i] = x[i] + 1e-30 * I;
        force[i] = -cimag(turn_energy(z, step) + slope * (apart(z, 1, 2) - 4.6)) / 1e-30;
        z[i] = x[i];
    }
    return creal(turn_energy(z, step) + slope * (apart(z, 1, 2) - 4.6));
}

/* The slope that the crease of "creased-turn" adds on the side of x. */
static double crease(const surface *s, const double *x)
{
    double axis = 0.0;
    for (int k = 0; k < 3; ++k) {
        axis += (x[6 + k] - x[3 + k]) * (x[6 + k] - x[3 + k]);
    }
    return is(s, "creased-turn") && sqrt(axis) > 4.6 ? -slope_jump : 0.0;
}

static double stepped(const surface *s)
{
    return is(s, "stepped-turn") ? energy_step : 0.0;
}

/* "stiff-saddle": a sech^2 barrier of opacity 18 at its crossover of 300 K. The mode along y is
 * softest beside the saddle, and a wall of y^4 keeps the path on y = 0. With a crease its
 * stiffness has two corners on one side, and the determinant does not converge there. In
 * "second-valley" a hole of the surface along y gives the orbit another one beside it. The energy
 * of "stepped-saddle", and not its force, rises by energy_step where y is more than 0.12 bohr. That
 * of "dropped-saddle" falls there by 1e-3 hartree. "bonded-saddle" has a higher barrier, a stiffer
 * mode along y that softens more, a weaker wall, and along z a bond of 3750 per cm whose frequency
 * rises by up to 7 % with y. h2 has xx, xy, yy, zz and yz. */
static void stiff_saddle(const surface *s, const double *x, double *energy, double *g1, double *h2)
{
    int creased = is(s, "creased-saddle"), bonded = is(s, "bonded-saddle");
    double top = (bonded ? 22.359899447721567 : 18.0) * kelvin * 300.0;
    double a = sqrt(2.0 * top / mass) / (2.0 * acos(-1.0) * kelvin * 300.0);
    double t = tanh(x[0] / a), c = 1.0 - t * t, y = x[1];
    double rigid = bonded ? 0.02644786792982519 : 0.012, held = bonded ? 0.002221035225062265 : 0.005;
    double less = bonded ? 0.7761029143009139 : 0.7, dip = bonded ? 3.5728237037384068 : 2.8;
    double c1 = -2.0 * t * c / a, c2 = (4.0 - 6.0 * c) * c / (a * a);
    double k = rigid * (1.0 - less * (1.0 - c) - dip * c * (1.0 - c));
    double by_c = rigid * (less - dip * (1.0 - 2.0 * c));
    double k1 = by_c * c1, k2 = by_c * c2 + 2.0 * dip * rigid * c1 * c1;
    double q = y / 0.3, e = 1.0 + q * q, more = 0.06758825781986383, z = x[2];
    double f = 1.0 + more * q * q / e, f1 = more * 2.0 * q / (e * e) / 0.3;
    double f2 = more * (2.0 - 6.0 * q * q) / (e * e * e) / 0.09;
    double bond = mass * 0.017108201202315404 * 0.017108201202315404;
    double kz = bonded ? bond * f * f : across, kz1 = bonded ? 2.0 * bond * f * f1 : 0.0;
    double kz2 = bonded ? 2.0 * bond * (f1 * f1 + f * f2) : 0.0;
    *energy = top * c + 0.5 * (k * y * y + kz * z * z) + held * y * y * y * y;
    g1[0] = top * c1 + 0.5 * k1 * y * y;
    g1[1] = k * y + 4.0 * held * y * y * y + 0.5 * kz1 * z * z;
    g1[2] = kz * z;
    h2[0] = top * c2 + 0.5 * k2 * y * y;
    h2[1] = k1 * y;
    h2[2] = k + 12.0 * held * y * y + 0.5 * kz2 * z * z;
    h2[3] = kz;
    h2[4] = kz1 * z;
    for (int i = 0; creased && i < 2; ++i) {
        double slope = i ? 0.02 : -0.02, u = x[0] - (i ? 0.3 : 0.1);
        if (u > 0.0) {
            *energy += 0.5 * slope * u * y * y;
            g1[0] += 0.5 * slope * y * y;
            g1[1] += slope * u * y;
            h2[1] += slope * y;
            h2[2] += slope * u;
        }
    }
    if (is(s, "second-valley")) {
        double wide = 0.1, u = (y - 0.7) / wide, well = -0.001 * exp(-0.5 * u * u);
        *energy += well;
        g1[1] -= well * u / wide;
        h2[2] += well * (u * u - 1.0) / (wide * wide);
    }
}

/* A barrier along x whose mode along y softens away from it, so that the path
 * leaves the line y = 0 in the cold. */
static const double top_of_line = 0.018968, half = 0.91544, stiff = 0.018497;
static const double softening = 0.057392, wall = 0.107294;

static double softens(const double *x, double *force)
{
    double well = 1.0 - x[0] * x[0] / (half * half), y2 = x[1] * x[1];
    force[0] = 4.0 * top_of_line * well * x[0] / (half * half) + 2.0 * softening * x[0] * y2;
    force[1] = -x[1] * (stiff - 2.0 * softening * x[0] * x[0] + 4.0 * wall * y2);
    force[2] = -across * x[2];
    return top_of_line * well * well + 0.5 * across * x[2] * x[2]
           + y2 * (0.5 * stiff - softening * x[0] * x[0] + wall * y2);
}

static void softens_product(const double *x, const double *v, double *product)
{
    double xx = 4.0 * top_of_line / (half * half) * (3.0 * x[0] * x[0] / (half * half) - 1.0)
                - 2.0 * softening * x[1] * x[1];
    double xy = -4.0 * softening * x[0] * x[1];
    double yy = stiff - 2.0 * softening * x[0] * x[0] + 12.0 * wall * x[1] * x[1];
    product[0] = xx * v[0] + xy * v[1];
    product[1] = xy * v[0] + yy * v[1];
    product[2] = across * v[2];
}

/* "walled": the barrier with a softer mode along y that ends at a wall of y^4. It is as stiff at
 * the saddle as on every orbit. In "walled-beside-soft" the mode along z is softer still, and
 * harmonic, so the exact rate over the harmonic saddle is the same. In "walled-beside-softer" it
 * is a third as stiff, and in "walled-beside-two" a second atom has another harmonic mode between
 * the two and two stiff ones. In "walled-creased" the
 * stiffness of the mode along z has two corners on one side, and the determinant does not
 * converge there. In "walled-beside-loose" the mode along z is three times as stiff at the
 * saddle as the one along y and gives way away from it until z^6 holds it. In
 * "walled-beside-falling" nothing holds it. */
static const double soft = 0.008200134287403255;

static double fence(const surface *s)
{
    return strncmp(s->id, "walled", 6) == 0 ? 0.05 : 0.0;
}

static int gives_way(const surface *s)
{
    return is(s, "walled-beside-loose") || is(s, "walled-beside-falling");
}

/* -0.05 z^4, and 0.07 z^6 where it is held, with the first two derivatives. */
static double giving_way(const surface *s, double z, double *slope, double *curvature)
{
    double fall = gives_way(s) ? 0.05 : 0.0, hold = is(s, "walled-beside-loose") ? 0.07 : 0.0;
    double z2 = z * z;
    *slope = z2 * z * (6.0 * hold * z2 - 4.0 * fall);
    *curvature = z2 * (30.0 * hold * z2 - 12.0 * fall);
    return z2 * z2 * (hold * z2 - fall);
}

static double stiffness_along_z(const surface *s, double x, double *slope)
{
    *slope = 0.0;
    if (!is(s, "walled-creased")) {
        return is(s, "walled-beside-soft")                                      ? 0.7 * soft
               : is(s, "walled-beside-softer") || is(s, "walled-beside-two")    ? soft / 3.0
               : gives_way(s)                                                   ? 3.0 * soft
                                                                                : across;
    }
    *slope = x > 0.1 && x < 0.3 ? -0.05 : 0.0;
    return across - 0.05 * fmin(fmax(x - 0.1, 0.0), 0.2);
}

/* The stiffness of the second atom of "walled-beside-two" along each axis. */
static double of_second_atom(int axis)
{
    return axis == 0 ? 0.6 * soft : (7.0 + axis) * soft;
}

/* "rotor": beside the barrier the atom goes round in the plane of y and z, 2 bohr from a point
 * below the saddle, with a hindrance of a fifth of kT at 233 K. */
static const double radius = 2.0, hindrance = 1.5e-4;

static double complex round_gradient(double complex y, double complex z, double complex *by_z)
{
    double complex up = z + radius, r = csqrt(y * y + up * up);
    double complex pull = across * (r - radius) / r, turn = 0.5 * hindrance / (r * r * r);
    *by_z = pull * up - turn * y * y;
    return pull * y + turn * up * y;
}

static double round_energy(double y, double z)
{
    double up = z + radius, r = sqrt(y * y + up * up);
    return 0.5 * across * (r - radius) * (r - radius) + 0.5 * hindrance * (1.0 - up / r);
}

/* The stiffness along y. In "ripples" it changes along x faster than the points on an orbit can
 * follow. */
static double stiffness(const surface *s, double x, double *slope, double *curvature)
{
    if (fence(s) > 0.0) {
        *slope = *curvature = 0.0;
        return soft;
    }
    double wave = 41.0 / width(), high = is(s, "ripples") ? 0.02 * across : 0.0;
    *slope = high * wave * cos(wave * x);
    *curvature = -high * wave * wave * sin(wave * x);
    return across + high * sin(wave * x);
}

int potlibc_evaluate(const surface *s, size_t count, const double *x, double *energy, double *force)
{
    double slope, bent, stiff_y = stiffness(s, x[0], &slope, &bent);
    double bends_z, stiff_z = stiffness_along_z(s, x[0], &bends_z), y2 = x[1] * x[1];
    double sech = 1.0 / cosh(x[0] / width());
    (void)count;
    if (turns(s)) {
        *energy = turn(x, crease(s, x), stepped(s), force);
        return SUCCESS;
    }
    if (is_stiff_saddle(s)) {
        double g1[3], h2[5];
        stiff_saddle(s, x, energy, g1, h2);
        if (fabs(x[1]) > 0.12) {
            *energy += is(s, "stepped-saddle") ? energy_step : is(s, "dropped-saddle") ? -1e-3 : 0.0;
        }
        for (int k = 0; k < 3; ++k) {
            force[k] = -g1[k];
        }
        return SUCCESS;
    }
    if (is(s, "softens")) {
        *energy = softens(x, force);
        return SUCCESS;
    }
    if (is(s, "free-pair")) {
        spring(x, force);
        *energy = 0.0;
        for (int k = 0; k < 3; ++k) {
            *energy += 0.5 * force[k] * force[k] / across;
        }
        return SUCCESS;
    }
    if (is(s, "zero")) {
        *energy = force[0] = force[1] = force[2] = 0.0;
        return SUCCESS;
    }
    if (fabs(x[0]) > 0.2) {
        if (is(s, "stops")) {
            exit(0);
        }
        if (is(s, "crashes")) {
            abort();
        }
        if (is(s, "not-finite")) {
            return NONFINITE_RESULT;
        }
    }
    double by_z, along_z;
    *energy = height() * sech * sech + 0.5 * (stiff_y * y2 + stiff_z * x[2] * x[2])
              + fence(s) * y2 * y2 + giving_way(s, x[2], &by_z, &along_z);
    if (is(s, "no-energy")) {
        *energy = 0.0;
    }
    force[0] = 2.0 * height() / width() * sech * sech * tanh(x[0] / width())
               - 0.5 * (slope * y2 + bends_z * x[2] * x[2]);
    force[1] = -stiff_y * x[1] - 4.0 * fence(s) * y2 * x[1];
    force[2] = -stiff_z * x[2] - by_z;
    if (is(s, "rotor")) {
        double complex pull_z;
        *energy = height() * sech * sech + round_energy(x[1], x[2]);
        force[1] = -creal(round_gradient(x[1], x[2], &pull_z));
        force[2] = -creal(pull_z);
    }
    for (int k = 0; k < 3 && is(s, "walled-beside-two"); ++k) {
        force[3 + k] = -of_second_atom(k) * x[3 + k];
        *energy -= 0.5 * force[3 + k] * x[3 + k];
    }
    return SUCCESS;
}

int potlibc_hessian_vector_product(const surface *s, size_t count, const double *x,
                                   const double *v, double *product)
{
    double sech = 1.0 / cosh(x[0] / width());
    double curvature =
        height() / (width() * width()) * sech * sech * (4.0 - 6.0 * sech * sech);
    double slope, bent, stiff_y = stiffness(s, x[0], &slope, &bent);
    double bends_z, stiff_z = stiffness_along_z(s, x[0], &bends_z), y2 = x[1] * x[1];
    (void)count;
    if (turns(s)) {
        double at[12], ahead[12], behind[12], largest = 1e-300;
        for (int i = 0; i < 12; ++i) {
            largest = fmax(largest, fabs(v[i]));
        }
        double step = 1e-4 / largest;
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < 12; ++i) {
                at[i] = x[i] + (side ? -step : step) * v[i];
            }
            turn(at, crease(s, x), stepped(s), side ? behind : ahead);
        }
        for (int i = 0; i < 12; ++i) {
            product[i] = (behind[i] - ahead[i]) / (2.0 * step);
        }
        return SUCCESS;
    }
    if (is_stiff_saddle(s)) {
        double energy, g1[3], h2[5];
        stiff_saddle(s, x, &energy, g1, h2);
        product[0] = h2[0] * v[0] + h2[1] * v[1];
        product[1] = h2[1] * v[0] + h2[2] * v[1] + h2[4] * v[2];
        product[2] = h2[4] * v[1] + h2[3] * v[2];
        return SUCCESS;
    }
    if (is(s, "softens")) {
        softens_product(x, v, product);
        return SUCCESS;
    }
    if (is(s, "free-pair")) {
        double pull[6];
        spring(v, pull);
        for (int k = 0; k < 6; ++k) {
            product[k] = -pull[k];
        }
        return SUCCESS;
    }
    if (is(s, "zero")) {
        product[0] = product[1] = product[2] = 0.0;
        return SUCCESS;
    }
    if (is(s, "noisy") || is(s, "noisier")) {
        /* An error of up to a hundredth, or as large as the curvature, that changes with the
           last digits of the place. */
        curvature *= 1.0 + (is(s, "noisy") ? 1e-2 : 1.0) * sin(1e9 * x[0]);
    }
    product[0] = (curvature + 0.5 * bent * y2) * v[0] + slope * x[1] * v[1]
                 + bends_z * x[2] * v[2];
    product[1] = slope * x[1] * v[0] + (stiff_y + 12.0 * fence(s) * y2) * v[1];
    double by_z, along_z;
    giving_way(s, x[2], &by_z, &along_z);
    product[2] = bends_z * x[2] * v[0] + (stiff_z + along_z) * v[2];
    if (is(s, "rotor")) {
        double complex y = x[1] + 1e-30 * I * v[1], z = x[2] + 1e-30 * I * v[2], pull_z;
        double complex pull_y = round_gradient(y, z, &pull_z);
        product[1] = cimag(pull_y) / 1e-30;
        product[2] = cimag(pull_z) / 1e-30;
    }
    for (int k = 0; k < 3 && is(s, "walled-beside-two"); ++k) {
        product[3 + k] = of_second_atom(k) * v[3 + k];
    }
    return SUCCESS;
}

const char *potlibc_status_string(int status)
{
    return status == NONFINITE_RESULT ? "the surface returned a non-finite result" : "failed";
}
