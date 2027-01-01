/* An rgpot engine for a molecule whose equal wells share a crossing point: a chain of four atoms
 * that is twisted or planar, or three atoms A-B-A with equal or unequal bonds. The numbers of the
 * configuration are in atomic units, energies are in eV and lengths in angstrom.
 *
 * Four atoms: energy, k and length of each bond, k and cosine of the turn between two bonds
 * (twice), and p1, p2 of `p1 cos + p2 cos^2` with the torsion.
 * Three atoms: energy, k and length of the mean bond, p2, p4 of `p2 d^2 + p4 d^4 + p1 d` with half
 * the difference `d` of the bonds, k and cosine of the turn between the bonds, and p1. With p1 the
 * two bonds are not equal although the atoms are. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988, bohr = 0.529177210903;

typedef struct {
    double p[16];
} engine;

int rgpot_engine_abi_version(void) { return 1; }

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t room)
{
    char text[1024] = {0};
    engine *made = calloc(1, sizeof *made);
    if (!made || size >= sizeof text) {
        snprintf(error, room, "the configuration is too long");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    char *next = text;
    for (int i = 0; i < 16; i++)
        made->p[i] = strtod(next, &next);
    return made;
}

void rgpot_engine_destroy(engine *made) { free(made); }

static double dot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void cross(const double *a, const double *b, double *c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static void add(double *sum, double factor, const double *part)
{
    for (int i = 0; i < 3; i++)
        sum[i] += factor * part[i];
}

/* Cosine between `a` and `b` with its two gradients. */
static double cosine(const double *a, const double *b, double *da, double *db)
{
    double la = sqrt(dot(a, a)), lb = sqrt(dot(b, b)), z = dot(a, b) / (la * lb);
    for (int i = 0; i < 3; i++) {
        da[i] = (b[i] / lb - z * a[i] / la) / la;
        db[i] = (a[i] / la - z * b[i] / lb) / lb;
    }
    return z;
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers, double *force,
                       double *energy, double *variance, const double *box, void *stress, void *more)
{
    (void)numbers, (void)variance, (void)box, (void)stress, (void)more;
    if (atoms != 3 && atoms != 4)
        return 1;
    const double *p = made->p + 1;
    double b[3][3], g[3][3] = {{0}}, length[3], da[3], db[3], v = made->p[0];
    int bonds = (int)atoms - 1;
    for (int k = 0; k < bonds; k++) {
        for (int i = 0; i < 3; i++)
            b[k][i] = (x[3 * k + 3 + i] - x[3 * k + i]) / bohr;
        length[k] = sqrt(dot(b[k], b[k]));
    }
    if (atoms == 4) {
        for (int k = 0; k < 3; k++) {
            double away = length[k] - p[2 * k + 1];
            v += 0.5 * p[2 * k] * away * away;
            add(g[k], p[2 * k] * away / length[k], b[k]);
        }
        for (int k = 0; k < 2; k++) {
            double away = cosine(b[k], b[k + 1], da, db) - p[7 + 2 * k];
            v += 0.5 * p[6 + 2 * k] * away * away;
            add(g[k], p[6 + 2 * k] * away, da);
            add(g[k + 1], p[6 + 2 * k] * away, db);
        }
        double first[3], second[3], turned[3];
        cross(b[0], b[1], first);
        cross(b[1], b[2], second);
        double c = cosine(first, second, da, db), slope = p[10] + 2 * p[11] * c;
        v += p[10] * c + p[11] * c * c;
        cross(b[1], da, turned), add(g[0], slope, turned);
        cross(da, b[0], turned), add(g[1], slope, turned);
        cross(b[2], db, turned), add(g[1], slope, turned);
        cross(db, b[1], turned), add(g[2], slope, turned);
    } else {
        double mean = (length[0] + length[1]) / 2 - p[1], d = (length[0] - length[1]) / 2;
        double away = cosine(b[0], b[1], da, db) - p[5];
        v += 0.5 * p[0] * mean * mean + p[2] * d * d + p[3] * d * d * d * d + p[6] * d + 0.5 * p[4] * away * away;
        double of_mean = p[0] * mean / 2, of_d = p[2] * d + 2 * p[3] * d * d * d + p[6] / 2;
        add(g[0], (of_mean + of_d) / length[0], b[0]);
        add(g[1], (of_mean - of_d) / length[1], b[1]);
        add(g[0], p[4] * away, da);
        add(g[1], p[4] * away, db);
    }
    *energy = v * hartree;
    memset(force, 0, 3 * (size_t)atoms * sizeof *force);
    for (int k = 0; k < bonds; k++) {
        add(force + 3 * k, hartree / bohr, g[k]);
        add(force + 3 * k + 3, -hartree / bohr, g[k]);
    }
    return 0;
}
