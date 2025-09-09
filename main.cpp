// Libraries
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cmath>
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <string>

#include "topol.h"
#include "gmres.h"

using namespace std;

// Dichiarazione delle funzioni ausiliarie
void apply_neumann_conditions(double* b_rhs, const int* neumann_nodes, const double* neumann_values, int num_neumann_nodes);
void apply_dirichlet_conditions(int nnt, int* iat, int* ja, double* coef_A, double* b_rhs, const int* dirichlet_nodes, const double* dirichlet_values, int num_dirichlet_nodes, int np);
double DET(const double* a, const double* b, const double* c);


//---------------------------------------------------------------------------------------------------------------------------------------------


// MAIN
int main(int argc, const char* argv[]) {

	// Avvio del cronometro per il tempo totale
	auto startTimeTotal = chrono::high_resolution_clock::now();

	// Controllo che ci siano i file di input e il numero di thread
	if (argc < 4) {
		fprintf(stderr, "Errore: Argomenti insufficienti.\n");
        fprintf(stderr, "Uso: %s [file .tetra] [file .coor] [numero_thread]\n", argv[0]);
		exit(1);
	}

	// Numero di thread da usare per il calcolo parallelo
	int np;
    np = stoi(argv[3]);

	// LETTURA FILES

	// Leggo gli elementi tetraedrici dal file
	ifstream tetra_file(argv[1]);
    if (!tetra_file.is_open()) {
        fprintf(stderr, "Errore: Impossibile aprire il file %s\n", argv[1]);
        exit(1);
    }

	int n_el;
	tetra_file >> n_el;

	int* tetra_buf = (int*) malloc(4 * n_el * sizeof(int));
	int** tetra = (int**) malloc(n_el * sizeof(int*));
	int k = 0;
	int junk;

	for (int i = 0; i < n_el; i++) {
		tetra[i] = &(tetra_buf[k]);
		k += 4;
		tetra_file >> junk;
		for (int j = 0; j < 4; j++) {
			tetra_file >> tetra[i][j];
            tetra[i][j]--; // Converto da 1-based a 0-based indexing
		}
		tetra_file >> junk;
	}
	tetra_file.close();

	// Calcolo il numero totale di nodi (nnt)
	int nnt = 0;
	for (int i = 0; i < n_el; i++)
		for (int j = 0; j < 4; j++)
			if (tetra[i][j] > nnt)
				nnt = tetra[i][j];
	nnt++;

	// Preparo la struttura dati della matrice (topologia in formato CRS)
	int nterm;
	int *iat = nullptr;
	int *ja = nullptr;
	topol(nnt, n_el, 100, tetra, nterm, iat, ja);

	// Leggo le coordinate dei nodi
	ifstream coord_file(argv[2]);
    if (!coord_file.is_open()) {
        fprintf(stderr, "Errore: Impossibile aprire il file %s\n", argv[2]);
        free(iat); free(ja); free(tetra); free(tetra_buf);
        exit(1);
    }
	int nn;
	coord_file >> nn;

	double* coord_buf = (double*) malloc(3 * nn * sizeof(double));
	double** coord = (double**) malloc(nn * sizeof(double*));
	k = 0;
	for (int i = 0; i < nn; i++) {
		coord[i] = &(coord_buf[k]);
		k += 3;
		coord_file >> junk;
		for (int j = 0; j < 3; j++) {
			coord_file >> coord[i][j];
		}
	}
	coord_file.close();

	//------------------------------------------------------------------------------

	// Imposto i parametri fisici del problema
	const double D[3] = {1.0, 1.0, 1.0};
	const double v[3] = {1.0, 1.0, 1.0};

	// Preparo i contenitori per le matrici globali
	double* cH = (double*) calloc(nterm, sizeof(double));
	double* cP = (double*) calloc(nterm, sizeof(double));
	double* cB = (double*) calloc(nterm, sizeof(double));

	auto startTime = chrono::high_resolution_clock::now();

    // MODIFICA: Calcolo della dimensione del dominio per ogni thread
    // Uso la divisione intera con "arrotondamento" per eccesso per distribuire i nodi
    int nodes_per_thread = (nnt + np - 1) / np;

	// Ciclo parallelo su tutti gli elementi della mesh
	#pragma omp parallel for num_threads(np) schedule(static)
	for (int k = 0; k < n_el; ++k) {
		// Matrici e vettori locali (allocati sullo stack per massima efficienza)
        double b[4], c[4], d[4];
        double Hl[4][4] = {{0}}, Pl[4][4] = {{0}}, Bl[4][4] = {{0}}; // inizializzati a zero
        int oth[3];

		// Coordinate dei 4 nodi del tetraedro k-esimo
		double* n0 = coord[tetra[k][0]];
		double* n1 = coord[tetra[k][1]];
		double* n2 = coord[tetra[k][2]];
		double* n3 = coord[tetra[k][3]];

		// Calcolo il volume del tetraedro
		double volume = (1.0 / 6.0) * (DET(n1, n2, n3) - DET(n0, n2, n3) + DET(n0, n1, n3) - DET(n0, n1, n2));

		// Calcolo i coefficienti b, c, d
		for (int i = 0; i < 4; ++i) {
			int kk = 0;
			for (int j = 0; j < 4; ++j) { if (j != i) oth[kk++] = j; }

			double *nj = coord[tetra[k][oth[0]]];
			double *nk = coord[tetra[k][oth[1]]];
			double *nm = coord[tetra[k][oth[2]]];

			double p1[3] = {nj[0], nj[1], nj[2]};
			double p2[3] = {nk[0], nk[1], nk[2]};
			double p3[3] = {nm[0], nm[1], nm[2]};

			b[i] = -( (p2[1]-p1[1])*(p3[2]-p1[2]) - (p2[2]-p1[2])*(p3[1]-p1[1]) );
			c[i] =  ( (p2[0]-p1[0])*(p3[2]-p1[2]) - (p2[2]-p1[2])*(p3[0]-p1[0]) );
			d[i] = -( (p2[0]-p1[0])*(p3[1]-p1[1]) - (p2[1]-p1[1])*(p3[0]-p1[0]) );
		}

		// Calcolo la matrice LOCALE
		for (int i = 0; i < 4; i++) {
			for (int j = 0; j < 4; j++) {
				Hl[i][j] = (D[0]*b[i]*b[j] + D[1]*c[i]*c[j] + D[2]*d[i]*d[j]) / (36.0 * abs(volume));
				Pl[i][j] = abs(volume) / 20.0;
				Bl[i][j] = (v[0]*b[j] + v[1]*c[j] + v[2]*d[j]) / 24.0;
			}
			Pl[i][i] *= 2.0;
		}

		// Ottengo l'ID del thread corrente una sola volta per elemento
        int current_id = omp_get_thread_num();

		// ASSEMBLY con controllo del dominio e atomic solo sui confini
		for (int i = 0; i < 4; i++) {
			int gi = tetra[k][i];

            // Determina quale thread "possiede" la riga gi
            int owner_tid = gi / nodes_per_thread;

			for (int j = 0; j < 4; j++) {
				int gj = tetra[k][j];
				for (int pos = iat[gi]; pos < iat[gi + 1]; ++pos){
					if (ja[pos] == gj){
                        if (owner_tid == current_id) {
                            // Scrittura locale: il thread possiede la riga, non serve atomic
                            cH[pos] += Hl[i][j];
                            cP[pos] += Pl[i][j];
                            cB[pos] += Bl[i][j];
                        } else {
                            // Scrittura su confine: un altro thread possiede la riga, serve atomic
                            #pragma omp atomic
                            cH[pos] += Hl[i][j];
                            #pragma omp atomic
                            cP[pos] += Pl[i][j];
                            #pragma omp atomic
                            cB[pos] += Bl[i][j];
                        }
						break;
					}
				}
			}
		}
	}

	auto endTime = chrono::high_resolution_clock::now();
	auto timeTaken = chrono::duration<double>(endTime - startTime);

	//------------------------------------------------------------------------------------

	// SISTEMA LINEARE e SOLUZIONE
	double dt = 0.1;

	double* coef_A = (double*) malloc(nterm * sizeof(double));

	#pragma omp parallel for schedule(static) num_threads(np)
	for (int pos = 0; pos < nterm; ++pos) {
		coef_A[pos] = cH[pos] + cB[pos] + (1.0 / dt) * cP[pos];
	}

	double* b_rhs = (double*) calloc(nnt, sizeof(double));


	// --- CONDIZIONI AL CONTORNO ---
	const int num_dirichlet_nodes = 3;
	int dirichlet_nodes[] = {0, 1, 2};
	double dirichlet_values[] = {10.0, 10.0, 10.0};

	const int num_neumann_nodes = 1;
	int neumann_nodes[] = {nnt - 1};
	double neumann_values[] = {-5.0};

	apply_neumann_conditions(b_rhs, neumann_nodes, neumann_values, num_neumann_nodes);
	apply_dirichlet_conditions(nnt, iat, ja, coef_A, b_rhs, dirichlet_nodes, dirichlet_values, num_dirichlet_nodes, np);

	//-----------------------------------------------------------------------------------

	// RISOLUZIONE E OUTPUT
	double* x = (double*) calloc(nnt, sizeof(double));

	int max_iter_gmres = 200;
	double tol_gmres = 1e-8;
	int m_gmres = 30;

	auto startTimeGmres = chrono::high_resolution_clock::now();
	gmres(nnt, iat, ja, coef_A, b_rhs, x, m_gmres, max_iter_gmres, tol_gmres, np);
	auto endTimeGmres = chrono::high_resolution_clock::now();
	auto timeTakenGmres = chrono::duration<double>(endTimeGmres - startTimeGmres);

	cout << "\nSoluzione x (primi 20 nodi):" << endl;
	cout << fixed << setprecision(10);
	const int print_limit = (nnt < 20) ? nnt : 20;
	for (int i = 0; i < print_limit; i++) {
		cout << "x[" << i << "] = " << x[i] << endl;
	}
	if (nnt > 20) {
		cout << "...\n";
	}

	auto endTimeTotal = std::chrono::high_resolution_clock::now();
	auto timeTakenTotal = std::chrono::duration<double>(endTimeTotal - startTimeTotal);

	printf("\nTempo di assemblaggio: %f secondi\n", timeTaken.count());
	printf("Tempo del risolutore GMRES: %f secondi\n", timeTakenGmres.count());
	printf("Tempo totale di esecuzione: %f secondi\n", timeTakenTotal.count());

	// Libero tutta la memoria allocata con malloc/calloc
	free(coord); free(coord_buf);
	free(tetra); free(tetra_buf);
	free(iat); free(ja);
	free(cH); free(cP); free(cB);
	free(coef_A); free(b_rhs); free(x);

	return 0;
}

//=================================================================================================
// FUNCTIONS
//=================================================================================================

double DET(const double* a, const double* b, const double* c) {
	return a[0] * (b[1]*c[2] - b[2]*c[1]) - a[1] * (b[0]*c[2] - b[2]*c[0]) + a[2] * (b[0]*c[1] - b[1]*c[0]);
}

//------------------------------------------------------------------------------------------------------------------

void apply_neumann_conditions(double* b_rhs, const int* neumann_nodes, const double* neumann_values, int num_neumann_nodes) {
	for (int i = 0; i < num_neumann_nodes; ++i) {
		int node_idx = neumann_nodes[i];
		double flux_value = neumann_values[i];
		b_rhs[node_idx] += flux_value;
	}
}

//-------------------------------------------------------------------------------------------------------------------

void apply_dirichlet_conditions(int nnt, int* iat, int* ja, double* coef_A, double* b_rhs, const int* dirichlet_nodes,
                                const double* dirichlet_values, int num_dirichlet_nodes, int np) {
    #pragma omp parallel for num_threads(np)
    for (int i = 0; i < nnt; ++i) {
		bool is_dirichlet_row = false;
		for (int k = 0; k < num_dirichlet_nodes; ++k) {
			if (i == dirichlet_nodes[k]) {
				is_dirichlet_row = true;
				break;
			}
		}
		if (is_dirichlet_row) continue;

		for (int pos = iat[i]; pos < iat[i + 1]; ++pos) {
			int j = ja[pos];
			for (int k = 0; k < num_dirichlet_nodes; ++k) {
				if (j == dirichlet_nodes[k]) {
					b_rhs[i] -= coef_A[pos] * dirichlet_values[k];
					break;
				}
			}
		}
	}

    for (int i = 0; i < num_dirichlet_nodes; ++i) {
        int node_idx = dirichlet_nodes[i];
        double node_val = dirichlet_values[i];

        for (int pos = iat[node_idx]; pos < iat[node_idx + 1]; ++pos) {
            coef_A[pos] = (ja[pos] == node_idx) ? 1.0 : 0.0;
        }
        b_rhs[node_idx] = node_val;
    }
}
