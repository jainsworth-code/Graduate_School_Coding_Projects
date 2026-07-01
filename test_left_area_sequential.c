#include <stdio.h>
#include <mpi.h>
#include <time.h>

int main(int argc, char **argv){
	FILE *fp;
	fp = fopen("test_function_left_area_seq.csv","w");
	
	// Initialize some variables
	int N = 1000;
	double f_x,x,dx,a,b,A_i,sum;
	
	// Calculate interval width
	a = 0.0;
	b = 1.0;
	dx = (b-a)/(double) N;
	// Calculate rectangle heights from a to b for N-1 intervals
	x = 0.0;
	sum = 0.0;
	for(int i=0;i<N-1;i++){
		x = x + dx;
		f_x = x;
		A_i = x*dx;
		sum = sum + A_i;
		fprintf(fp,"%d,%f,%f,%f,%f\n",i,x,f_x,A_i,sum);
	}
	fclose(fp);

}
