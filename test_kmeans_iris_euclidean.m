%1. Start with k centroids by putting them at random points here k =2
%2. Compute distance of every point from centroid and cluster them accordingly
%3. Adjust centroid so they become center of gravity of given cluster
%4. Again recluster every point based on distance with adjusted centroid
%5. Reiterate until data points stop changing cluster
%6. Again adjust centroids

clc;
clear all;

fp = fopen('test_kmeans_iris.dat','w');

N = 6;

%Generate two individual clusters using randn()
n = 150; % instances
m = 4; % features 
Dist = 3; % distributions
k =3; % clusters

X = csvread('iris_raw.csv');
X = resize(X,size(X,1),size(X,2)-1);

X_1 = X(1:50,:);
X_2 = X(51:100,:);
X_3 = X(101:150,:);

%m= size(X,2);

mean_X = mean(X);
std_X = std(std(X));
max_X  = max(max(X));
min_X  = min(min(X));

% 1. Generate k=3 centroids;
for i=1:k
  X_cm(:,i) = (rand(m,1).*max_X -rand(m,1).*min_X)./std_X;
endfor

##%Gaussian Distributions eq. Dist
##for i=1:Dist
##  X_raw(:,:,i) = randn(n,m).*2*i+10;
##endfor
##
##%Convert layered Dist into augmented 2D total instance matrix
##X = reshape(X_raw,[n*Dist m 1]);
##
##% 1. Generate k=3 centroids;
##for i=1:k
##  X_cm(:,i) = randn(m,1).*3+10 -randn(m,1).*3-5;
##endfor

% 4-6. Iterate the following steps until convergence of the centroids
for iterations = 1: N
  % 2. Calculate the Euclidean distance between points,X, and the centroids
  [D D_sq D_sum D_sqrt] = euclidean_distance(X,X_cm);
  dist = D_sqrt;
   
  % Clustering of data into 3 classes
  count_1 = 0;
  count_2 = 0;
  count_3 = 0;
  for i=1:size(X,1)
    if dist(i,1) <= dist(i,2) && dist(i,1) <= dist(i,3)
      count_1 = count_1 +1;
      C_1(count_1,1) = X(i,1);
      C_1(count_1,2) = X(i,2); 
      C_1(count_1,3) = X(i,3);
      C_1(count_1,4) = X(i,4);
      
    elseif dist(i,2) <= dist(i,3) 
      count_2 = count_2 +1;
      C_2(count_2,1) = X(i,1);
      C_2(count_2,2) = X(i,2);
      C_2(count_2,3) = X(i,3);
      C_2(count_2,4) = X(i,4);
    else
      count_3 = count_3 +1;
      C_3(count_3,1) = X(i,1);
      C_3(count_3,2) = X(i,2); 
      C_3(count_3,3) = X(i,3);
      C_3(count_3,4) = X(i,4);
    endif
  endfor 
  
  C_1 = resize(C_1,[count_1 m]);
  C_2 = resize(C_2,[count_2 m]);
  C_3 = resize(C_3,[count_3 m]);
  
  % 3. Recalculate the centroids for the 3 classes
  X_cm_1_new(1) = sum(C_1(:,1))./size(C_1,1);
  X_cm_1_new(2) = sum(C_1(:,2))./size(C_1,1);
  X_cm_1_new(3) = sum(C_1(:,3))./size(C_1,1);
  X_cm_1_new(4) = sum(C_1(:,4))./size(C_1,1);

  X_cm_2_new(1) = sum(C_2(:,1))./size(C_2,1);
  X_cm_2_new(2) = sum(C_2(:,2))./size(C_2,1);
  X_cm_2_new(3) = sum(C_2(:,3))./size(C_2,1);
  X_cm_2_new(4) = sum(C_2(:,4))./size(C_2,1);
  
  X_cm_3_new(1) = sum(C_3(:,1))./size(C_3,1);
  X_cm_3_new(2) = sum(C_3(:,2))./size(C_3,1);
  X_cm_3_new(3) = sum(C_3(:,3))./size(C_3,1);
  X_cm_3_new(4) = sum(C_3(:,4))./size(C_3,1);

  X_cm_1 = X_cm_1_new; 
  X_cm_2 = X_cm_2_new; 
  X_cm_3 = X_cm_3_new;
  X_cm = [X_cm_1' X_cm_2' X_cm_3'];
endfor

  subplot(1,4,1);
  plot3(X_1(:,1),X_1(:,2),X_1(:,3),'ro');
  hold on;
  plot3(X_2(:,1),X_2(:,2),X_2(:,3),'bo');
  hold on;
  plot3(X_3(:,1),X_3(:,2),X_3(:,3),'go');

  subplot(1,4,2);
  plot3(X_1(:,1),X_1(:,3),X_1(:,4),'ro');
  hold on;
  plot3(X_2(:,1),X_2(:,3),X_2(:,4),'bo');
  hold on;
  plot3(X_3(:,1),X_3(:,3),X_3(:,4),'go');

  subplot(1,4,3);
  plot3(X_1(:,2),X_1(:,3),X_1(:,4),'ro');
  hold on;
  plot3(X_2(:,2),X_2(:,3),X_2(:,4),'bo');
  hold on;
  plot3(X_3(:,2),X_3(:,3),X_3(:,4),'go');

  subplot(1,4,4);
  plot3(X_1(:,1),X_1(:,2),X_1(:,4),'ro');
  hold on;
  plot3(X_2(:,1),X_2(:,2),X_2(:,4),'bo');
  hold on;
  plot3(X_3(:,1),X_3(:,2),X_3(:,4),'go');

  figure;
  subplot(1,4,1);
  plot3(C_1(:,1),C_1(:,2),C_1(:,3),'r+');
  hold on;
  plot3(C_2(:,1),C_2(:,2),C_2(:,3),'b+');
  hold on;
  plot3(C_3(:,1),C_3(:,2),C_3(:,3),'g+');

  subplot(1,4,2);
  plot3(C_1(:,1),C_1(:,3),C_1(:,4),'r+');
  hold on;
  plot3(C_2(:,1),C_2(:,3),C_2(:,4),'b+');
  hold on;
  plot3(C_3(:,1),C_3(:,3),C_3(:,4),'g+');

  subplot(1,4,3);
  plot3(C_1(:,2),C_1(:,3),C_1(:,4),'r+');
  hold on;
  plot3(C_2(:,2),C_2(:,3),C_2(:,4),'b+');
  hold on;
  plot3(C_3(:,2),C_3(:,3),C_3(:,4),'g+');

  subplot(1,4,4);
  plot3(C_1(:,1),C_1(:,2),C_1(:,4),'r+');
  hold on;
  plot3(C_2(:,1),C_2(:,2),C_2(:,4),'b+');
  hold on;
  plot3(C_3(:,1),C_3(:,2),C_3(:,4),'g+');
  figure;
  
  subplot(2,2,1);
  plot3(C_1(:,1),'r+');
  subplot(2,2,2);
  plot3(C_2(:,1),'b+');
  subplot(2,2,3);
  plot3(C_3(:,1),'g+');
  subplot(2,2,4)
  plot3(C_1(:,1),'r+');
  hold on;
  plot3(C_2(:,1),'b+');
  hold on;
  plot3(C_3(:,1),'g+');

SIZE = [size(C_1,1) size(C_2,1) size(C_3,1)];
disp(SIZE)

fprintf(fp,'%d %d %d\n',SIZE(1),SIZE(2),SIZE(3));
fprintf(fp,'%f %f %f %f\n',X_cm_1(1),X_cm_1(2),X_cm_1(1),X_cm_1(2));
fprintf(fp,'%f %f %f %f\n',X_cm_2(1),X_cm_2(2),X_cm_2(1),X_cm_2(2));
fprintf(fp,'%f %f %f %f\n',X_cm_3(1),X_cm_3(2),X_cm_3(1),X_cm_3(2));
fclose(fp);