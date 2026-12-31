/* An rgpot engine for three atoms, the second in the middle. The configuration has ten numbers in
 * atomic units: the energy at a place, the place (both bonds and the cosine of the angle), and
 * the slopes and curvatures there. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const double hartree = 27.211386245988, bohr = 0.529177210903;
typedef struct { double c, at[3], g[3], k[3]; } engine;
int rgpot_engine_abi_version(void) { return 1; }
engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t n)
{
    char text[1024] = {0};
    engine *e = calloc(1, sizeof *e);
    if (!e || size >= sizeof text) { snprintf(error, n, "too long"); free(e); return NULL; }
    memcpy(text, config, size);
    char *p = text;
    e->c = strtod(p, &p);
    for (int i = 0; i < 3; i++) e->at[i] = strtod(p, &p);
    for (int i = 0; i < 3; i++) e->g[i] = strtod(p, &p);
    for (int i = 0; i < 3; i++) e->k[i] = strtod(p, &p);
    return e;
}
void rgpot_engine_destroy(engine *e) { free(e); }
int rgpot_engine_force(engine *e, long atoms, const double *x, const int *numbers, double *f,
                       double *energy, double *variance, const double *box, void *t, void *u)
{
    (void)numbers, (void)variance, (void)box, (void)t, (void)u;
    if (atoms != 3) return 1;
    double a[3], b[3], la = 0, lb = 0, dot = 0;
    for (int i = 0; i < 3; i++) {
        a[i] = (x[i] - x[3 + i]) / bohr;
        b[i] = (x[6 + i] - x[3 + i]) / bohr;
        la += a[i] * a[i]; lb += b[i] * b[i]; dot += a[i] * b[i];
    }
    la = sqrt(la); lb = sqrt(lb);
    double q[3] = {la, lb, dot / (la * lb)}, s[3], v = e->c;
    for (int i = 0; i < 3; i++) {
        double d = q[i] - e->at[i];
        v += d * (e->g[i] + 0.5 * e->k[i] * d);
        s[i] = e->g[i] + e->k[i] * d;
    }
    *energy = v * hartree;
    for (int i = 0; i < 3; i++) {
        double ga = s[0] * a[i] / la + s[2] * (b[i] / (la * lb) - q[2] * a[i] / (la * la));
        double gb = s[1] * b[i] / lb + s[2] * (a[i] / (la * lb) - q[2] * b[i] / (lb * lb));
        f[i] = -ga * hartree / bohr;
        f[6 + i] = -gb * hartree / bohr;
        f[3 + i] = -f[i] - f[6 + i];
    }
    return 0;
}
