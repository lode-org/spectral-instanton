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
    {"lower-middle", 3, {8, 6, 8}},
    {"softens", 1, {1}},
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
           is(s, "lower-well") || is(s, "lower-middle");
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
 * hartree below the first, and the lowest crossing is above that one. The equal bonds of
 * "lower-middle" have two wells that are images, and between them, where both have the same length,
 * a third one 0.002 hartree lower. The crossings are above the two. The last value is the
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
    if (is(s, "lower-middle")) {
        double complex mean = (a + b) / 2 - 2.25, t = (a - b) * (a - b) / 0.25;
        double complex bend = 0.063 * u + 0.02 * u * u;
        values[0] = 0.2 * mean * mean + (1 - t) * (1 - t) * (0.006 * t - 0.002) + bend;
        values[1] = 0.2 * (mean - 0.5) * (mean - 0.5) + 0.02 * (1 - t) * (1 - t) + bend;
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

/* The stiffness along y. In "ripples" it changes along x faster than the points on an orbit can
 * follow. */
static double stiffness(const surface *s, double x, double *slope, double *curvature)
{
    double wave = 41.0 / width(), high = is(s, "ripples") ? 0.02 * across : 0.0;
    *slope = high * wave * cos(wave * x);
    *curvature = -high * wave * wave * sin(wave * x);
    return across + high * sin(wave * x);
}

int potlibc_evaluate(const surface *s, size_t count, const double *x, double *energy, double *force)
{
    double slope, bent, stiff_y = stiffness(s, x[0], &slope, &bent);
    double sech = 1.0 / cosh(x[0] / width());
    (void)count;
    if (turns(s)) {
        *energy = turn(x, crease(s, x), stepped(s), force);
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
    *energy = height() * sech * sech + 0.5 * (stiff_y * x[1] * x[1] + across * x[2] * x[2]);
    if (is(s, "no-energy")) {
        *energy = 0.0;
    }
    force[0] = 2.0 * height() / width() * sech * sech * tanh(x[0] / width())
               - 0.5 * slope * x[1] * x[1];
    force[1] = -stiff_y * x[1];
    force[2] = -across * x[2];
    return SUCCESS;
}

int potlibc_hessian_vector_product(const surface *s, size_t count, const double *x,
                                   const double *v, double *product)
{
    double sech = 1.0 / cosh(x[0] / width());
    double curvature =
        height() / (width() * width()) * sech * sech * (4.0 - 6.0 * sech * sech);
    double slope, bent, stiff_y = stiffness(s, x[0], &slope, &bent);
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
    product[0] = (curvature + 0.5 * bent * x[1] * x[1]) * v[0] + slope * x[1] * v[1];
    product[1] = slope * x[1] * v[0] + stiff_y * v[1];
    product[2] = across * v[2];
    return SUCCESS;
}

const char *potlibc_status_string(int status)
{
    return status == NONFINITE_RESULT ? "the surface returned a non-finite result" : "failed";
}
