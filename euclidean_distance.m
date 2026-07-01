function [D D_sq D_sum D_sqrt] = euclidean_distance(X,X_cm)
  for k=1:size(X_cm,2);
    for i=1:size(X,2)
      for j=1:size(X,1)
        D(j,i,k) = (X(j,i).-X_cm(i,k));
      endfor
    endfor 
   endfor 
  
  for j=1:size(X_cm,2)
   D_sq(:,:,j) = D(:,:,j).*D(:,:,j);
   for i=1:size(X,1)
    D_sum(i,j) = sum(D_sq(i,:,j));
    D_sqrt(i,j) = sqrt(D_sum(i,j));
  endfor
endfor
endfunction