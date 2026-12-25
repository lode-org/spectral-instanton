/* A stand-in for libpotlibc.so with small surfaces of known answers and of known
 * faults. It repeats the declarations of potlibc.h that spectral-instanton
 * calls. LATER_VERSION adds the calls that potlibc has only after version
 * 0.2.2. */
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
    int numbers[3];
} surface;

/* Every surface with one atom is the barrier with a fault. */
static const surface surfaces[] = {
    {"barrier", 1, {1}},     {"stops", 1, {1}},      {"crashes", 1, {1}},
    {"not-finite", 1, {1}},  {"zero", 1, {1}},       {"no-energy", 1, {1}},
    {"water", 3, {8, 1, 1}}, {"methyl", 2, {0, 1}},  {"h3plusuno", 3, {1, 1, 1}},
    {"any-size", 0, {0}},    {"no-charge", 1, {1}},
    {"free-pair", 2, {1, 1}},
};

/* sech^2 barrier of mass 1 u with opacity 12 at its crossover of 300 K, and two
 * harmonic directions across it. */
static const double kelvin = 3.1668115634556e-6;
static const double mass = 1822.888486209;
static const double across = 0.05;

static int is(const surface *s, const char *id)
{
    return strcmp(s->id, id) == 0;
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
    static const double origin[9] = {0.0};
    *m = (potlibc_metadata){s->id,  s->atoms, s->numbers, origin, "", "bohr",
                            "hartree", "hartree/bohr", 7};
    return SUCCESS;
}

#ifdef LATER_VERSION
int potlibc_get_atom(const surface *s, size_t i, potlibc_atom *atom)
{
    if (s->numbers[i] == 0) {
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
    if (is(s, "barrier")) {
        *geometry = (potlibc_reference_geometry){1, top, "top of the barrier", "b.f"};
    } else if (is(s, "stops")) {
        *geometry = (potlibc_reference_geometry){2, side, "test input", "s.f"};
    } else {
        *geometry = (potlibc_reference_geometry){0, NULL, "", ""};
    }
    return SUCCESS;
}
#endif

int potlibc_evaluate(const surface *s, size_t count, const double *x, double *energy, double *force)
{
    double sech = 1.0 / cosh(x[0] / width());
    (void)count;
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
    *energy = height() * sech * sech + 0.5 * across * (x[1] * x[1] + x[2] * x[2]);
    if (is(s, "no-energy")) {
        *energy = 0.0;
    }
    force[0] = 2.0 * height() / width() * sech * sech * tanh(x[0] / width());
    force[1] = -across * x[1];
    force[2] = -across * x[2];
    return SUCCESS;
}

int potlibc_hessian_vector_product(const surface *s, size_t count, const double *x,
                                   const double *v, double *product)
{
    double sech = 1.0 / cosh(x[0] / width());
    double curvature =
        height() / (width() * width()) * sech * sech * (4.0 - 6.0 * sech * sech);
    (void)count;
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
    product[0] = curvature * v[0];
    product[1] = across * v[1];
    product[2] = across * v[2];
    return SUCCESS;
}

const char *potlibc_status_string(int status)
{
    return status == NONFINITE_RESULT ? "the surface returned a non-finite result" : "failed";
}
