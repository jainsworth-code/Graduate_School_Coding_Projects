%1. Start with k centroids by putting them at random points here k =2
%2. Compute distance of every point from centroid and cluster them accordingly
%3. Adjust centroid so they become center of gravity of given cluster
%4. Again recluster every point based on distance with adjusted centroid
%5. Reiterate until data points stop changing cluster
%6. Again adjust centroids

clc;
clear all;

fp = fopen('test_kmeans_diabetes.dat','w');

X_diabetes_raw = csvread('raw_diabetes.csv');

count_d = 0;
count_nd = 0;
for i=1:size(X_diabetes_raw,1)
  if X_diabetes_raw(i,9) == 1
    count_d = count_d+1;
    y_d(count_d) = i;
  else
    count_nd = count_nd +1;
    y_nd(count_nd) = i;
  endif 
endfor
y_d = y_d';
y_nd = y_nd';



X_diabetes_raw = X_diabetes_raw(:,1:8);



N = 5; % iterations 

%Generate two individual clusters using randn()
n = 768; % instances
m = 8; % features 
Dist = 2; % distributions
k =2; % clusters

%Gaussian Distributions eq. Dist
%for i=1:Dist
  %X_raw(:,:,i) = randn(n,m).*2*i+10;
%endfor

%Convert layered Dist into augmented 2D total instance matrix
%X = reshape(X_raw,[n*Dist m 1]);
X = X_diabetes_raw;
mean_X = mean(X);
std_X = std(std(X));
max_X = max(max(X));
min_X = min(min(X));

% 1. Generate k=2 centroids;
for i=1:k
  X_cm(:,i) = (rand(m,1).*max_X -rand(m,1).*min_X)./std_X;
endfor

% 4-6. Iterate the following steps until convergence of the centroids
for iterations = 1: N
  % 2. Calculate the Euclidean distance between points,X, and the centroids
  [D D_sq D_sum D_sqrt] = euclidean_distance(X,X_cm);
  dist = D_sqrt;
   
  % Clustering of data into 2 classes
  count_1 = 0;
  count_2 = 0;
  for i=1:size(X,1)
    if dist(i,1) <= dist(i,2) 
      count_1 = count_1 +1;
      y_C_1(count_1) = i;
      for j=1:size(X,2)
        C_1(count_1,j) = X(i,j);
      endfor        
    else 
      count_2 = count_2 +1;
      y_C_2(count_2) = i;
      for j=1:size(X,2)
        C_2(count_2,j) = X(i,j);
      endfor 
    endif
  endfor 
  
  C_1 = resize(C_1,[count_1 m]);
  C_2 = resize(C_2,[count_2 m]);
  
  y_C_1 = resize(y_C_1,[count_1 1]);
  y_C_2 = resize(y_C_2,[count_2 1]);
  
  % 3. Recalculate the centroids for the 3 classes
  for i=1:m
    X_cm_1_new(i) = sum(C_1(:,i))./size(C_1,1);
    X_cm_2_new(i) = sum(C_2(:,i))./size(C_2,1); 
  endfor
  
  X_cm_1 = X_cm_1_new; 
  X_cm_2 = X_cm_2_new; 
  
  X_cm = [X_cm_1' X_cm_2'];
endfor

SIZE = [size(C_1,1) size(C_2,1)];
ACTUAL = [count_d count_nd];
disp(SIZE)
disp(ACTUAL)    

fprintf(fp,'%d %d %d\n',SIZE(1),SIZE(2));
fprintf(fp,'%f %f %f %f\n',X_cm_1(1),X_cm_1(2));
fprintf(fp,'%f %f %f %f\n',X_cm_2(1),X_cm_2(2));
fclose(fp);

subplot(2,2,1);
plot(y_d,'ro');
hold on;
plot(y_C_1,'g+');

subplot(2,2,2);
plot(y_nd,'ro');
hold on;
plot(y_C_2,'g+');

subplot(2,2,3);
plot(y_d,'ro');
hold on;
plot(y_C_2,'g+');

subplot(2,2,4);
plot(y_nd,'ro');
hold on;
plot(y_C_1,'g+');

figure;
subplot(1,4,1);
plot3(C_1(:,2),'r+');
hold on;
plot3(C_2(:,2),'b+');
subplot(1,4,2);
plot3(C_1(:,6),'r+');
hold on;
plot3(C_2(:,6),'b+');
subplot(1,4,3);
plot3(C_1(:,5),'r+');
hold on;
plot3(C_2(:,5),'b+');
subplot(1,4,4);
plot3(C_1(:,2),C_1(:,6),C_1(:,5),'r+');
hold on;
plot3(C_2(:,2),C_2(:,6),C_2(:,5),'b+');

figure;
subplot(1,3,1);
plot3(C_1(:,1),'r+')
subplot(1,3,2);
plot3(C_2(:,1),'b+')
subplot(1,3,3);
plot3(C_1(:,1),'r+');
hold on;
plot3(C_2(:,1),'b+');

count_1_tn = 0;
count_1_tp = 0;
tt_1 = ismember(y_d,y_C_1);
for i=1:size(tt_1,1)
  if tt_1(i,1) == 1
    count_1_tp = count_1_tp + 1;
    count_1_TP(count_1_tp) = i;
  else
    count_1_tn = count_1_tn +1;
    count_1_TN(count_1_tn) = i;
  endif
endfor
count_1_TP =count_1_TP';
count_1_TN =count_1_TN';

count_2_tn = 0;
count_2_tp = 0;
tt_2 = ismember(y_nd,y_C_2);
for i=1:size(tt_2,1)
  if tt_2(i,1) == 1
    count_2_tp = count_2_tp + 1;
    count_2_TP(count_2_tp) = i;
  else
    count_2_tn = count_2_tn +1;
    count_2_TN(count_2_tn) = i;
  endif
endfor
count_2_TP =count_2_TP';
count_2_TN =count_2_TN';

t_table1 = [size(count_1_TP,1) size(count_1_TN,1)];
t_table2 = [size(count_2_TP,1) size(count_2_TN,1)];

fprintf('\n')
fprintf('T1: %d %d\n',size(count_1_TP,1),size(count_1_TN,1))
fprintf('T2: %d %d\n',size(count_2_TP,1),size(count_2_TN,1))
