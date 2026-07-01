#include <stdio.h>
#include <mpi.h>
#include <time.h>

int main(int argc, char **argv){
	FILE *fp;
	fp = fopen("test_function_trap_area_seq.csv","w");
	
	// Initialize some variables
	int N = 1000;
	double f_x[N],x[N],dx,a,b,A_i,sum;
	
	// Calculate interval width
	a = 0.0;
	b = 1.0;
	dx = (b-a)/(double) N;
	// Calculate rectangle heights from a to b for N-1 intervals
	sum = 0.0;
	for(int i=0;i<N;i++){
		sum = sum + dx;
		x[i] = sum;
		f_x[i] = x[i];
	}
	
	sum = 0.0;
	for(int i=0;i<N-1;i++){
		A_i = 0.5*dx*(f_x[i]+f_x[i+1]);
		sum = sum + A_i;
		fprintf(fp,"%d,%f,%f,%f,%f\n",i,x[i],f_x[i],A_i,sum);
	}
	fclose(fp);

}
