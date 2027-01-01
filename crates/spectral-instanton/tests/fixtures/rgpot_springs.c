/* An rgpot engine of springs between atoms, for a state whose shape is known in closed form. The
 * configuration is text with one term on each line, in hartree and bohr, and atoms from 0:
 *   energy E                a constant
 *   spring I J K R          K / 2 (r - R)^2 with the distance r of I and J
 *   morse I J D A R         D (1 - exp(-A (r - R)))^2
 *   pull I J G R            G (r - R)
 *   bend I J L A B C        A d^2 + B d^3 + C d^4 with d = r(I, J) - r(I, L)
 *   cosine I J L G K C      G d + K / 2 d^2 with the cosine C + d of the angle at J */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

enum { MOST_TERMS = 32 };

typedef struct {
    char kind;
    int atoms[3];
    double values[3];
} term;

typedef struct {
    int count;
    term terms[MOST_TERMS];
} engine;

int rgpot_engine_abi_version(void)
{
    return 1;
}

static int read_term(const char *line, term *out)
{
    int *a = out->atoms;
    double *v = out->values;
    if (sscanf(line, "energy %lf", v) == 1) {
        out->kind = 'e';
    } else if (sscanf(line, "spring %d %d %lf %lf", a, a + 1, v, v + 1) == 4) {
        out->kind = 's';
    } else if (sscanf(line, "morse %d %d %lf %lf %lf", a, a + 1, v, v + 1, v + 2) == 5) {
        out->kind = 'm';
    } else if (sscanf(line, "pull %d %d %lf %lf", a, a + 1, v, v + 1) == 4) {
        out->kind = 'p';
    } else if (sscanf(line, "bend %d %d %d %lf %lf %lf", a, a + 1, a + 2, v, v + 1, v + 2) == 6) {
        out->kind = 'b';
    } else if (sscanf(line, "cosine %d %d %d %lf %lf %lf", a, a + 1, a + 2, v, v + 1, v + 2) == 6) {
        out->kind = 'c';
    } else {
        return 0;
    }
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char *text = calloc(size + 1, 1);
    engine *made = calloc(1, sizeof *made);
    if (text == NULL || made == NULL) {
        snprintf(error, error_size, "no memory");
        free(text);
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    for (char *line = strtok(text, "\n"); line != NULL; line = strtok(NULL, "\n")) {
        if (made->count == MOST_TERMS || !read_term(line, &made->terms[made->count])) {
            snprintf(error, error_size, "not a term: %s", line);
            free(text);
            free(made);
            return NULL;
        }
        made->count++;
    }
    free(text);
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    free(made);
}

static double distance(const double *x, int i, int j)
{
    double square = 0.0;
    for (int k = 0; k < 3; k++) {
        double part = (x[3 * i + k] - x[3 * j + k]) / bohr;
        square += part * part;
    }
    return sqrt(square);
}

/* Adds the forces of a distance whose energy has this slope. */
static void push(const double *x, int i, int j, double slope, double *forces)
{
    double scale = slope / distance(x, i, j) * hartree / (bohr * bohr);
    for (int k = 0; k < 3; k++) {
        double part = scale * (x[3 * i + k] - x[3 * j + k]);
        forces[3 * i + k] -= part;
        forces[3 * j + k] += part;
    }
}

/* Adds the forces of the angle at `j` whose energy has this slope along its cosine. */
static void turn(const double *x, int i, int j, int l, double cosine, double slope, double *forces)
{
    double sides[2] = {distance(x, i, j), distance(x, l, j)};
    double scale = slope * hartree / (bohr * bohr);
    for (int k = 0; k < 3; k++) {
        double one = (x[3 * i + k] - x[3 * j + k]) / sides[0];
        double other = (x[3 * l + k] - x[3 * j + k]) / sides[1];
        double first = scale * (other - cosine * one) / sides[0];
        double last = scale * (one - cosine * other) / sides[1];
        forces[3 * i + k] -= first;
        forces[3 * l + k] -= last;
        forces[3 * j + k] += first + last;
    }
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    double sum = 0.0;
    memset(forces, 0, 3 * atoms * sizeof *forces);
    for (int n = 0; n < made->count; n++) {
        const term *one = &made->terms[n];
        const int *a = one->atoms;
        const double *v = one->values;
        if (one->kind == 'e') {
            sum += v[0];
            continue;
        }
        if (a[0] >= atoms || a[1] >= atoms || a[2] >= atoms) {
            return 1;
        }
        double length = distance(x, a[0], a[1]);
        if (one->kind == 'b') {
            double d = length - distance(x, a[0], a[2]);
            double slope = 2.0 * v[0] * d + 3.0 * v[1] * d * d + 4.0 * v[2] * d * d * d;
            sum += v[0] * d * d + v[1] * d * d * d + v[2] * d * d * d * d;
            push(x, a[0], a[1], slope, forces);
            push(x, a[0], a[2], -slope, forces);
        } else if (one->kind == 'c') {
            double across = distance(x, a[0], a[2]);
            double other = distance(x, a[1], a[2]);
            double cosine =
                (length * length + other * other - across * across) / (2.0 * length * other);
            double d = cosine - v[2];
            sum += (v[0] + 0.5 * v[1] * d) * d;
            turn(x, a[0], a[1], a[2], cosine, v[0] + v[1] * d, forces);
        } else if (one->kind == 's') {
            sum += 0.5 * v[0] * (length - v[1]) * (length - v[1]);
            push(x, a[0], a[1], v[0] * (length - v[1]), forces);
        } else if (one->kind == 'm') {
            double left = exp(-v[1] * (length - v[2]));
            sum += v[0] * (1.0 - left) * (1.0 - left);
            push(x, a[0], a[1], 2.0 * v[0] * v[1] * left * (1.0 - left), forces);
        } else {
            sum += v[0] * (length - v[1]);
            push(x, a[0], a[1], v[0], forces);
        }
    }
    *energy = sum * hartree;
    return 0;
}
