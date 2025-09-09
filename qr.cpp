// qr.cpp CORRETTO

#include <iostream>
#include <cmath>
#include <omp.h>
#include <cstdlib>
#include "utils.h"

// Calcola la fattorizzazione QR ridotta A = QR.
// Le matrici Q (m x n) e R (n x n) devono essere pre-allocate.

void QR(double** A, int m, int n, double** Q, double** R, int np) {

    double* v = (double*) malloc(m * sizeof(double));

    for (int j = 0; j < n; j++) {

        for (int i = 0; i < m; i++) {
            v[i] = A[i][j];
        }

        for (int k = 0; k < j; k++) {
            double r_kj = 0.0;

            for (int i = 0; i < m; i++) {
                r_kj += v[i] * Q[i][k];
            }
            R[k][j] = r_kj;

            // Sottraggo la proiezione da v.
            for (int i = 0; i < m; i++) {
                v[i] -= R[k][j] * Q[i][k];
            }
        }

        R[j][j] = norm(v, m, np);

        if (R[j][j] < 1e-14) {
            for (int i = 0; i < m; i++) {
                Q[i][j] = 0.0;
            }
        } else {
            for (int i = 0; i < m; i++) {
                Q[i][j] = v[i] / R[j][j];
            }
        }
    }
    free(v);
}
