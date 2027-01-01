/* An rgpot engine for one harmonic state of a bath, as a molecule that moves and turns freely.
 *
 * The vibrations of the molecule at its reference geometry are the modes of the bath. A
 * geometry is moved and turned onto the reference with the condition of Eckart,
 *     u = R (x - c),   sum_a m_a r_a x u_a = 0,
 * and the energy is E + sum_k w_k^2 (q_k - c_k)^2 / 2 with q_k = sum_a m_a^(1/2) b_ka (u_a - r_a).
 *
 * The configuration is text in atomic units: E, the numbers of atoms and of modes, then mass and
 * reference of each atom, then w_k and c_k of each mode. The vectors b_k are the coordinates of
 * the atoms in their order, made orthogonal to the rigid motions and to those before. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ATOMS = 16, COORDINATES = 3 * ATOMS };

static const double bohr = 0.529177210903;    /* angstrom */
static const double hartree = 27.211386245988; /* eV */

typedef struct {
    double bottom;
    int atoms;
    int modes;
    double mass[ATOMS];
    double reference[ATOMS][3];
    double frequency[COORDINATES];
    double centre[COORDINATES];
    double mode[COORDINATES][COORDINATES];
} engine;

/* RgpotEngineCaps of rgpot/engine_c_abi.h. */
typedef struct {
    unsigned size;
    int reentrancy;
    int per_image_instances;
    int batched;
    int rest[7];
} capabilities;

static void cross(const double *a, const double *b, double *out)
{
    for (int k = 0; k < 3; k++) {
        int l = (k + 1) % 3, m = (k + 2) % 3;
        out[k] = a[l] * b[m] - a[m] * b[l];
    }
}

/* Takes the first `count` rows out of `v` and scales it to one. Returns 0 for a dependent one. */
static int orthogonal(double (*rows)[COORDINATES], int count, double *v, int size)
{
    double length = 0.0;
    for (int pass = 0; pass < 3; pass++) {
        for (int row = 0; row < count; row++) {
            double part = 0.0;
            for (int k = 0; k < size; k++) {
                part += rows[row][k] * v[k];
            }
            for (int k = 0; k < size; k++) {
                v[k] -= part * rows[row][k];
            }
        }
        length = 0.0;
        for (int k = 0; k < size; k++) {
            length += v[k] * v[k];
        }
        length = sqrt(length);
        if (length < 1e-3) {
            return 0;
        }
        for (int k = 0; k < size; k++) {
            v[k] /= length;
        }
    }
    return 1;
}

static int prepare(engine *made)
{
    static const int rigid = 6;
    double rows[COORDINATES][COORDINATES] = {{0}};
    int size = 3 * made->atoms, count = 0;
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < made->atoms; a++) {
            rows[count][3 * a + k] = sqrt(made->mass[a]);
        }
        count += orthogonal(rows, count, rows[count], size);
    }
    for (int k = 0; k < 3; k++) {
        double axis[3] = {k == 0, k == 1, k == 2};
        for (int a = 0; a < made->atoms; a++) {
            double turn[3];
            cross(axis, made->reference[a], turn);
            for (int l = 0; l < 3; l++) {
                rows[count][3 * a + l] = sqrt(made->mass[a]) * turn[l];
            }
        }
        count += orthogonal(rows, count, rows[count], size);
    }
    for (int k = 0; k < size && count < size; k++) {
        memset(rows[count], 0, sizeof rows[count]);
        rows[count][k] = 1.0;
        count += orthogonal(rows, count, rows[count], size);
    }
    memcpy(made->mode, rows + rigid, (size_t)(size - rigid) * sizeof rows[0]);
    return count == size && made->modes == size - rigid;
}

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    engine *made = calloc(1, sizeof *made);
    char *text = calloc(size + 1, 1);
    int good = 0;
    if (made != NULL && text != NULL) {
        memcpy(text, config, size);
        char *at = text;
        made->bottom = strtod(at, &at);
        made->atoms = (int)strtol(at, &at, 10);
        made->modes = (int)strtol(at, &at, 10);
        good = made->atoms > 2 && made->atoms <= ATOMS && made->modes <= COORDINATES;
        for (int a = 0; good && a < made->atoms; a++) {
            made->mass[a] = strtod(at, &at);
            for (int k = 0; k < 3; k++) {
                made->reference[a][k] = strtod(at, &at);
            }
        }
        for (int k = 0; good && k < made->modes; k++) {
            made->frequency[k] = strtod(at, &at);
            made->centre[k] = strtod(at, &at);
        }
        good = good && prepare(made);
    }
    free(text);
    if (!good) {
        snprintf(error, error_size, "the configuration of the bath is not complete");
        free(made);
        return NULL;
    }
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    free(made);
}

/* The turn with the smallest distance, as the largest eigenvector of the matrix of Horn. */
static void closest_turn(double s[3][3], double turn[3][3])
{
    double trace = s[0][0] + s[1][1] + s[2][2];
    double skew[3] = {s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]};
    double h[4][4], v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    h[0][0] = trace;
    for (int i = 0; i < 3; i++) {
        h[0][i + 1] = h[i + 1][0] = skew[i];
        for (int j = 0; j < 3; j++) {
            h[i + 1][j + 1] = s[i][j] + s[j][i] - (i == j ? trace : 0.0);
        }
    }
    for (int sweep = 0; sweep < 40; sweep++) {
        for (int p = 0; p < 4; p++) {
            for (int q = p + 1; q < 4; q++) {
                if (h[p][q] == 0.0) {
                    continue;
                }
                double angle = 0.5 * atan2(2.0 * h[p][q], h[q][q] - h[p][p]);
                double c = cos(angle), n = sin(angle);
                for (int k = 0; k < 4; k++) {
                    double a = h[k][p], b = h[k][q];
                    h[k][p] = c * a - n * b;
                    h[k][q] = n * a + c * b;
                }
                for (int k = 0; k < 4; k++) {
                    double a = h[p][k], b = h[q][k];
                    h[p][k] = c * a - n * b;
                    h[q][k] = n * a + c * b;
                }
                for (int k = 0; k < 4; k++) {
                    double a = v[k][p], b = v[k][q];
                    v[k][p] = c * a - n * b;
                    v[k][q] = n * a + c * b;
                }
            }
        }
    }
    int top = 0;
    for (int k = 1; k < 4; k++) {
        top = h[k][k] > h[top][top] ? k : top;
    }
    double w = v[0][top], x = v[1][top], y = v[2][top], z = v[3][top];
    double all[3][3] = {
        {w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)},
        {2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)},
        {2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z}};
    memcpy(turn, all, sizeof all);
}

/* The solution of a x = b for a symmetric matrix. */
static void solve(double a[3][3], const double *b, double *x)
{
    double rows[3][3], determinant = 0.0;
    for (int k = 0; k < 3; k++) {
        cross(a[(k + 1) % 3], a[(k + 2) % 3], rows[k]);
    }
    for (int k = 0; k < 3; k++) {
        determinant += a[0][k] * rows[0][k];
    }
    for (int k = 0; k < 3; k++) {
        x[k] = (rows[0][k] * b[0] + rows[1][k] * b[1] + rows[2][k] * b[2]) / determinant;
    }
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != made->atoms) {
        return 1;
    }
    double centre[3] = {0}, total = 0.0, moments[3][3] = {{0}}, turn[3][3];
    double u[ATOMS][3], slope[ATOMS][3] = {{0}};
    for (int a = 0; a < atoms; a++) {
        total += made->mass[a];
        for (int k = 0; k < 3; k++) {
            centre[k] += made->mass[a] * x[3 * a + k] / bohr;
        }
    }
    for (int a = 0; a < atoms; a++) {
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                moments[i][j] += made->mass[a] * (x[3 * a + i] / bohr - centre[i] / total)
                                 * made->reference[a][j];
            }
        }
    }
    closest_turn(moments, turn);
    for (int a = 0; a < atoms; a++) {
        for (int i = 0; i < 3; i++) {
            u[a][i] = 0.0;
            for (int j = 0; j < 3; j++) {
                u[a][i] += turn[i][j] * (x[3 * a + j] / bohr - centre[j] / total);
            }
        }
    }
    *energy = made->bottom;
    for (int k = 0; k < made->modes; k++) {
        double q = -made->centre[k];
        for (int a = 0; a < atoms; a++) {
            for (int i = 0; i < 3; i++) {
                q += sqrt(made->mass[a]) * made->mode[k][3 * a + i]
                     * (u[a][i] - made->reference[a][i]);
            }
        }
        double pull = made->frequency[k] * made->frequency[k] * q;
        *energy += 0.5 * pull * q;
        for (int a = 0; a < atoms; a++) {
            for (int i = 0; i < 3; i++) {
                slope[a][i] += pull * sqrt(made->mass[a]) * made->mode[k][3 * a + i];
            }
        }
    }
    /* A step of the atoms turns the frame too: the part of the torque goes to the reference. */
    double torque[3] = {0}, stiffness[3][3] = {{0}}, change[3];
    for (int a = 0; a < atoms; a++) {
        double part[3], along = 0.0;
        cross(u[a], slope[a], part);
        for (int i = 0; i < 3; i++) {
            torque[i] += part[i];
            along += made->mass[a] * u[a][i] * made->reference[a][i];
        }
        for (int i = 0; i < 3; i++) {
            stiffness[i][i] += along;
            for (int j = 0; j < 3; j++) {
                stiffness[i][j] -= 0.5 * made->mass[a]
                                   * (u[a][i] * made->reference[a][j]
                                      + u[a][j] * made->reference[a][i]);
            }
        }
    }
    solve(stiffness, torque, change);
    for (int a = 0; a < atoms; a++) {
        double part[3];
        cross(change, made->reference[a], part);
        for (int i = 0; i < 3; i++) {
            slope[a][i] -= made->mass[a] * part[i];
        }
        for (int j = 0; j < 3; j++) {
            forces[3 * a + j] = 0.0;
            for (int i = 0; i < 3; i++) {
                forces[3 * a + j] -= turn[i][j] * slope[a][i] * hartree / bohr;
            }
        }
    }
    *energy *= hartree;
    return 0;
}

int rgpot_engine_caps(const engine *made, capabilities *out)
{
    (void)made;
    capabilities all = {.size = sizeof all};
    memcpy(out, &all, out->size < sizeof all ? out->size : sizeof all);
    return 0;
}
