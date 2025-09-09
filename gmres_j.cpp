#include <iostream>
#include <cmath>
#include <omp.h>
#include <cstdlib>
#include <cstring>

#include "utils.h"
#include "qr.h"


void gmres(int nrows, int* iat, int* ja, double* coef, double* b, double* x, int n, int max_iter, double tol, int np) {

    for (int i = 0; i < nrows; i++) {
        x[i] = 0.0;
    }

    // PRE-ALLOCAZIONE
    double* diag = (double*)malloc(nrows * sizeof(double));
    double* z0 = (double*)malloc(nrows * sizeof(double));
    double* w = (double*)malloc(nrows * sizeof(double));
    double* z = (double*)malloc(nrows * sizeof(double));

	double** V = (double**)malloc((max_iter + 1) * sizeof(double*));
	double* Vbuff = (double*)malloc(nrows * (max_iter + 1) * sizeof(double));
	double** H = (double**)malloc((max_iter + 1) * sizeof(double*));
	double* Hbuff = (double*)calloc((max_iter + 1) * max_iter, sizeof(double));

	for (int i = 0; i <= max_iter; i++) {
        V[i] = &Vbuff[i * nrows];
        H[i] = &Hbuff[i * max_iter];
    }

    double* y_temp = (double*)malloc(max_iter * sizeof(double));
    double* rhs_ls = (double*)malloc((max_iter + 1) * sizeof(double));
    double* res_ls = (double*)malloc((max_iter + 1) * sizeof(double));

    int max_m = max_iter + 1;
    int max_n = max_iter;
    double** Q_temp = (double**)malloc(max_m * sizeof(double*));
    double* Q_temp_buff = (double*)malloc(max_m * max_n * sizeof(double));
    double** R_temp = (double**)malloc(max_n * sizeof(double*));
    double* R_temp_buff = (double*)calloc(max_n * max_n, sizeof(double));

    for(int i = 0; i < max_m; ++i) Q_temp[i] = &Q_temp_buff[i * max_n];
    for(int i = 0; i < max_n; ++i) R_temp[i] = &R_temp_buff[i * max_n];

    double* y = (double*)malloc(max_iter * sizeof(double));
    double* Ax = (double*)malloc(nrows * sizeof(double));
    double* r = (double*)malloc(nrows * sizeof(double));

    for (int i = 0; i < nrows; i++) {
        diag[i] = 1.0;
        for (int j = iat[i]; j < iat[i + 1]; j++) {
            if (ja[j] == i) {
            diag[i] = coef[j]; break;
            }
        }
    }

    for (int i = 0; i < nrows; i++) z0[i] = b[i] / diag[i];

    double beta = norm(z0, nrows, np);

    // Exit condition
    if (beta < tol) { goto cleanup; }

	for (int i = 0; i < nrows; i++) V[0][i] = z0[i] / beta;

	int k;

    for (k = 0; k < max_iter; k++) {

        //matvec_csr(nrows, iat, ja, coef, V[k], w, np);
        matvec_csr(nrows, iat, ja, coef, V[k], w, np);

        for (int i = 0; i < nrows; i++) z[i] = w[i] / diag[i];

        for (int j = 0; j <= k; j++) {
            H[j][k] = dot(z, V[j], nrows, np);
            axpy(z, V[j], -H[j][k], nrows, np);
        }

        H[k + 1][k] = norm(z, nrows, np);

        if (H[k + 1][k] < 1e-14) { k++; break; }

        for (int i = 0; i < nrows; i++) V[k + 1][i] = z[i] / H[k + 1][k];

        // CALCOLO DEL RESIDUO
        int current_m = k + 2;
        int current_n = k + 1;

        // Risoluzione del sistema dei minimi quadrati per y_temp
        QR(H, current_m, current_n, Q_temp, R_temp, np);
        memset(rhs_ls, 0, (max_iter + 1) * sizeof(double));

        // Calcolo g = Q_temp^T * (beta * e1)
        for(int i=0; i < current_n; ++i) {
            rhs_ls[i] = Q_temp[0][i] * beta;
        }

        // Risolvi sistema triangolare R_temp * y = g
        for (int i = k; i >= 0; i--) {
            double sum = 0.0;
            for (int j = i + 1; j <= k; j++) {
                sum += R_temp[i][j] * y_temp[j];
            }
            y_temp[i] = (rhs_ls[i] - sum) / R_temp[i][i];
        }

        // Calcola esplicitamente il residuo del sistema piccolo: res = beta*e1 - H*y
        memset(res_ls, 0, (max_iter + 1) * sizeof(double));
        res_ls[0] = beta;

        for (int i = 0; i < current_m; i++) {
            double hy_i = 0.0;
            for (int j = 0; j < current_n; j++) {
                hy_i += H[i][j] * y_temp[j];
            }
            res_ls[i] -= hy_i;
        }

        double res_norm = norm(res_ls, current_m, np);
        printf("Iterazione %d: ||b - A*x_k|| = %.12e\n", k + 1, res_norm);

        if (res_norm < tol) { k++; break; }
    }

    // Calcolo della soluzione finale x = V_k * y_k
    for (int j = 0; j < k; j++) {
        axpy(x, V[j], y_temp[j], nrows, np);
    }

    // Verifica residuo finale
    matvec_csr(nrows, iat, ja, coef, x, Ax, np);
    for (int i = 0; i < nrows; ++i) r[i] = b[i] - Ax[i];
    printf("Residuo finale ||b - A*x|| = %.12f\n", norm(r, nrows, np));

cleanup:
    free(diag); free(z0);
    free(Vbuff); free(V);
    free(Hbuff); free(H);
    free(w); free(z);
    free(y_temp); free(rhs_ls); free(res_ls);
    free(Q_temp_buff); free(Q_temp);
    free(R_temp_buff); free(R_temp);
    free(y); free(Ax); free(r);
}
