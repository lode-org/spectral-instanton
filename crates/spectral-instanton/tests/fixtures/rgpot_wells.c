/* An rgpot engine of a hydrogen atom between two others, with a well on either side of the
 * barrier. The configuration is text with one term on each line, in hartree and bohr, and atoms
 * from 0. With r the distance of I and J:
 *   leps X H Y  D A R S  D A R S  D A R S   three pairs XH, HY and XY, each with its Sato number
 *   spring I J K R                          K / 2 (r - R)^2
 *   link I J K R A B L C                    the same times 1 / (1 + exp(L (r(A, B) - C)))
 *   well I J D L R                          -D exp(-L (r - R)^2)
 *   tail I J Q N C                          Q / (r^2 + C^2)^(N / 2)
 *   jump I J C E                            E where r is larger than C
 *   couple I J K L A R B C D                A (r - R)^2 (r(K, L) - B) where r(I, K) is from C to D
 * The gradient is the imaginary part of the energy at a complex step. */
#include <complex.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double hartree = 27.211386245988;
static const double bohr = 0.529177210903;

enum { MOST_TERMS = 64, MOST_ATOMS = 16 };

typedef struct {
    char kind;
    int atoms[4];
    double v[12];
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
    double *v = out->v;
    if (sscanf(line, "leps %d %d %d %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", a, a + 1,
               a + 2, v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8, v + 9, v + 10,
               v + 11) == 15) {
        out->kind = 'l';
    } else if (sscanf(line, "spring %d %d %lf %lf", a, a + 1, v, v + 1) == 4) {
        out->kind = 's';
    } else if (sscanf(line, "link %d %d %lf %lf %d %d %lf %lf", a, a + 1, v, v + 1, a + 2, a + 3,
                      v + 2, v + 3) == 8) {
        out->kind = 'k';
    } else if (sscanf(line, "well %d %d %lf %lf %lf", a, a + 1, v, v + 1, v + 2) == 5) {
        out->kind = 'w';
    } else if (sscanf(line, "tail %d %d %lf %lf %lf", a, a + 1, v, v + 1, v + 2) == 5) {
        out->kind = 't';
    } else if (sscanf(line, "jump %d %d %lf %lf", a, a + 1, v, v + 1) == 4) {
        out->kind = 'j';
    } else if (sscanf(line, "couple %d %d %d %d %lf %lf %lf %lf %lf", a, a + 1, a + 2, a + 3,
                      v, v + 1, v + 2, v + 3, v + 4) == 9) {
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

static double complex distance(const double complex *x, int i, int j)
{
    double complex square = 0.0;
    for (int k = 0; k < 3; k++) {
        double complex part = x[3 * i + k] - x[3 * j + k];
        square += part * part;
    }
    return csqrt(square);
}

static double complex leps(const double complex *x, const term *one)
{
    static const int pairs[3][2] = {{0, 1}, {1, 2}, {0, 2}};
    double complex sum = 0.0, exchange[3];
    for (int n = 0; n < 3; n++) {
        const double *v = one->v + 4 * n;
        double sato = v[3];
        double complex r = distance(x, one->atoms[pairs[n][0]], one->atoms[pairs[n][1]]);
        double complex once = cexp(-v[1] * (r - v[2]));
        double scale = v[0] / (4.0 * (1.0 + sato));
        sum += scale * ((3.0 + sato) * once * once - (2.0 + 6.0 * sato) * once);
        exchange[n] = scale * ((1.0 + 3.0 * sato) * once * once - (6.0 + 2.0 * sato) * once);
    }
    double complex square = 0.0;
    for (int n = 0; n < 3; n++) {
        double complex apart = exchange[n] - exchange[(n + 1) % 3];
        square += 0.5 * apart * apart;
    }
    return sum - csqrt(square);
}

static double complex energy_at(const engine *made, const double complex *x)
{
    double complex sum = 0.0;
    for (int n = 0; n < made->count; n++) {
        const term *one = &made->terms[n];
        const double *v = one->v;
        if (one->kind == 'l') {
            sum += leps(x, one);
            continue;
        }
        double complex r = distance(x, one->atoms[0], one->atoms[1]);
        if (one->kind == 's' || one->kind == 'k') {
            double complex part = 0.5 * v[0] * (r - v[1]) * (r - v[1]);
            if (one->kind == 'k') {
                double complex other = distance(x, one->atoms[2], one->atoms[3]);
                double complex away = v[2] * (other - v[3]);
                part = creal(away) > 200.0 ? 0.0 : part / (1.0 + cexp(away));
            }
            sum += part;
        } else if (one->kind == 'w') {
            sum -= v[0] * cexp(-v[1] * (r - v[2]) * (r - v[2]));
        } else if (one->kind == 't') {
            sum += v[0] * cexp(-0.5 * v[1] * clog(r * r + v[2] * v[2]));
        } else if (one->kind == 'c') {
            double complex other = distance(x, one->atoms[2], one->atoms[3]);
            double complex away = distance(x, one->atoms[0], one->atoms[2]);
            double complex inside = 0.0;
            if (creal(away) < v[4] + 200.0) {
                inside = 1.0 / (1.0 + cexp(away - v[4])) - 1.0 / (1.0 + cexp(away - v[3]));
            }
            sum += v[0] * (r - v[1]) * (r - v[1]) * (other - v[2]) * inside;
        } else if (creal(r) > v[0]) {
            sum += v[1];
        }
    }
    return sum;
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    const double step = 1e-30;
    double complex at[3 * MOST_ATOMS] = {0.0};
    if (atoms > MOST_ATOMS) {
        return 1;
    }
    for (int n = 0; n < made->count; n++) {
        for (int k = 0; k < 4; k++) {
            if (made->terms[n].atoms[k] >= atoms) {
                return 1;
            }
        }
    }
    for (long i = 0; i < 3 * atoms; i++) {
        at[i] = x[i] / bohr;
    }
    *energy = creal(energy_at(made, at)) * hartree;
    for (long i = 0; i < 3 * atoms; i++) {
        at[i] += I * step;
        forces[i] = -cimag(energy_at(made, at)) / step * hartree / bohr;
        at[i] = creal(at[i]);
    }
    return 0;
}
