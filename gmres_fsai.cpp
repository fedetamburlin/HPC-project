#include <iostream>
#include <cmath>
#include <omp.h>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <map>
#include <chrono>

#include "utils.h"
#include "qr.h"

using namespace std;


static void solve_dense_lu(double** A, double* b, double* x, int n) {

    // Risolve il sistema denso con la Fattorizzazione LU

	// Decomposizione LU
    for (int i = 0; i < n; i++) {
        for (int k = i; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++) {
                sum += A[i][j] * A[j][k];
            }
            A[i][k] -= sum;
        }
        for (int k = i + 1; k < n; k++) {
            if (abs(A[i][i]) < 1e-12) continue;
            double sum = 0.0;
            for (int j = 0; j < i; j++) {
                sum += A[k][j] * A[j][i];
            }
            A[k][i] = (A[k][i] - sum) / A[i][i];
        }
    }

    double* y = (double*)malloc(n * sizeof(double));

    // Risoluzione Ly=b
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < i; j++) {
            sum += A[i][j] * y[j];
        }
        y[i] = b[i] - sum;
    }

    // Risoluzione Ux=y
    for (int i = n - 1; i >= 0; i--) {
        double sum = 0.0;
        for (int j = i + 1; j < n; j++) {
            sum += A[i][j] * x[j];
        }
        if (abs(A[i][i]) < 1e-12) {
             x[i] = 0.0;
             continue;
        }
        x[i] = (y[i] - sum) / A[i][i];
    }

    free(y);
}

//---------------------------------------------------------------------------------------

static double get_value_csr(int row, int col, int nrows, const int* iat, const int* ja, const double* coef) {

    // Trova i coefficienti

    for (int i = iat[row]; i< iat[row + 1]; ++i) {
        if (ja[i] == col) {
            return coef[i];
        }
    }
    return 0.0;
}

//---------------------------------------------------------------------------------------------

void compute_fsai_preconditioner(int nrows, int* A_iat, int* A_ja, double* A_coef,
								int** M_iat_ptr, int** M_ja_ptr, double** M_coef_ptr, int np) {

    // Calcola il precondizionatore

    // PATTERN di M: identico a quello di A
    int nnz = A_iat[nrows];
    *M_iat_ptr = (int*)malloc((nrows + 1) * sizeof(int));
    *M_ja_ptr = (int*)malloc(nnz * sizeof(int));
    *M_coef_ptr = (double*)malloc(nnz * sizeof(double));

    memcpy(*M_iat_ptr, A_iat, (nrows + 1) * sizeof(int));
    memcpy(*M_ja_ptr, A_ja, nnz * sizeof(int));

    int* M_iat = *M_iat_ptr;
    double* M_coef = *M_coef_ptr;

    // Calcola i coefficienti di M in parallelo
    #pragma omp parallel for schedule(static) num_threads(np)
    for (int i = 0; i < nrows; ++i) {

        // Estrai il pattern di sparsità per la riga i (J_i)
        int pattern_start = A_iat[i];
        int pattern_end = A_iat[i+1];
        int pattern_size = pattern_end - pattern_start;

        // Costruisco la sottomatrice densa B = A(J_i, J_i)
        double** B = (double**)malloc(pattern_size * sizeof(double*));
        for(int k=0; k<pattern_size; ++k) {
            B[k] = (double*)malloc(pattern_size * sizeof(double));
        }

        for (int row_k = 0; row_k < pattern_size; ++row_k) {
            for (int col_k = 0; col_k < pattern_size; ++col_k) {
                int original_row = A_ja[pattern_start + row_k];
                int original_col = A_ja[pattern_start + col_k];
                B[row_k][col_k] = get_value_csr(original_row, original_col, nrows, A_iat, A_ja, A_coef);
            }
        }

        // Costruisci il vettore rhs (e_i ristretto a J_i)
        double* rhs = (double*)calloc(pattern_size, sizeof(double));
        int diag_pos = -1;
        for(int k=0; k<pattern_size; ++k){
            if(A_ja[pattern_start + k] == i) {
                diag_pos = k;
                break;
            }
        }
        if (diag_pos != -1) {
            rhs[diag_pos] = 1.0;
        }

        // Risolvi il sistema denso, scrivi direttamente nel segmento di memoria di M_coef
        double* x_sol = &M_coef[pattern_start];
        solve_dense_lu(B, rhs, x_sol, pattern_size);

        // Cleanup
        for(int k=0; k<pattern_size; ++k) free(B[k]);
        free(B);
        free(rhs);

    } // END PARALLEL REGION

}

//----------------------------------------------------------------------------------------------------------------

void gmres(int nrows, int* iat, int* ja, double* coef, double* b, double* x, int n, int max_iter, double tol, int np) {

    for (int i = 0; i < nrows; i++) {
        x[i] = 0.0;
    }

    // Calcolo del preconditioner FSAI
    int* M_iat;
    int* M_ja;
    double* M_coef;

    printf("Computing FSAI preconditioner\n");
    auto startTimeFSAI = chrono::high_resolution_clock::now();
    compute_fsai_preconditioner(nrows, iat, ja, coef, &M_iat, &M_ja, &M_coef, np);
    auto endTimeFSAI = chrono::high_resolution_clock::now();
    chrono::duration<double> timeTakenFSAI = endTimeFSAI - startTimeFSAI;
    printf("FSAI preconditioner computed in %f seconds.\n", timeTakenFSAI.count());

    // PRE-ALLOCAZIONE
    double* z0 = (double*)malloc(nrows * sizeof(double));
    double* w = (double*)malloc(nrows * sizeof(double));
    double* z = (double*)malloc(nrows * sizeof(double));

	double** V = (double**)malloc((max_iter + 1) * sizeof(double*));
	double* Vbuff = (double*)malloc(nrows * (max_iter + 1) * sizeof(double));
	double** H = (double**)malloc((max_iter + 1) * sizeof(double*));
	double* Hbuff = (double*)calloc((max_iter + 1) * max_iter, sizeof(double));

	for (int i = 0; i <= max_iter; i++) V[i] = &Vbuff[i * nrows];
    for (int i = 0; i <= max_iter; i++) H[i] = &Hbuff[i * max_iter];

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

    // Applica preconditioner FSAI al residuo iniziale (z0 = M * b)
    matvec_csr(nrows, M_iat, M_ja, M_coef, b, z0, np);

    double beta = norm(z0, nrows, np);
    if (beta < tol) { goto cleanup; }

	for (int i = 0; i < nrows; i++) V[0][i] = z0[i] / beta;

    int k;
    for (k = 0; k < max_iter; k++) {
        matvec_csr(nrows, iat, ja, coef, V[k], w, np);
		matvec_csr(nrows, M_iat, M_ja, M_coef, w, z, np);

        for (int j = 0; j <= k; j++) {
            H[j][k] = dot(z, V[j], nrows, np);
            axpy(z, V[j], -H[j][k], nrows, np);
        }
        H[k + 1][k] = norm(z, nrows, np);

        if (H[k + 1][k] < 1e-14) { k++; break; }

        for (int i = 0; i < nrows; i++) V[k + 1][i] = z[i] / H[k + 1][k];

        int current_m = k + 2;
        int current_n = k + 1;

        QR(H, current_m, current_n, Q_temp, R_temp, np);

        memset(rhs_ls, 0, (max_iter + 1) * sizeof(double));
        for(int i=0; i < current_n; ++i) {
            rhs_ls[i] = Q_temp[0][i] * beta;
        }

        for (int i = k; i >= 0; i--) {
            double sum = 0.0;
            for (int j = i + 1; j <= k; j++) {
                sum += R_temp[i][j] * y_temp[j];
            }
            if(abs(R_temp[i][i]) < 1e-14) y_temp[i] = 0.0;
            else y_temp[i] = (rhs_ls[i] - sum) / R_temp[i][i];
        }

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

    // Calcolo della soluzione finale x = V_k * y_temp
    for (int j = 0; j < k; j++) {
        axpy(x, V[j], y_temp[j], nrows, np);
    }

    // Verifica finale
    matvec_csr(nrows, iat, ja, coef, x, Ax, np);
    for (int i = 0; i < nrows; ++i) r[i] = b[i] - Ax[i];

    //printf("Final GMRES iterations: %d\n", k);
    printf("Final residual ||b - A*x|| = %.12e\n", norm(r, nrows, np));

cleanup:
    free(M_iat); free(M_ja); free(M_coef);
    free(z0);
    free(Vbuff); free(V);
    free(Hbuff); free(H);
    free(w); free(z);
    free(y_temp); free(rhs_ls); free(res_ls);
    free(Q_temp_buff); free(Q_temp);
    free(R_temp_buff); free(R_temp);
    free(y); free(Ax); free(r);
}
