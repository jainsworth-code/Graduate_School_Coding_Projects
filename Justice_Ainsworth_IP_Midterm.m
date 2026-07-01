%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Name: Justice Ainsworth
% Course: CS_4750-5750, IP
% Date: 3-7-2023
% Days: T,Th
% Time: 3:30-4:45 pm
% Zoom: ID = 93030932261
% Program: ip_sobel_prewitt_random_image_nxn.m
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; % Clears screen
clear all; % Clears memory buffer
pkg load image;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%% Begin Program %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%% Input Image %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%% Read in original image %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
f_original = imread('ip_test_image.jpg');
% Display original image, f_original
%subplot(1,6,1);
%imshow(f_original);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%% Preprocessing %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
n= 100;
m= 100;
f_nxm = imresize(f_original,[n,m]); % nxmx3 RGB image
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%Seperate The Three Layers, RGB %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[ f_r f_g f_b ] = seperate_layers_rgb(f_nxm);
%subplot(1,6,2);
%imshow(f_nxm);
%imshow(f_r);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%% Sobel Gradient %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
S_x= [1 ,0 ,-1; 2,0,-2; 1, 0 ,-1]; %Horizontal Gradient
S_y= [1,2,1; 0,0, 0; -1, -2 ,-1]; %Vertical Gradient

f_Sx = conv2(im2double(f_r),S_x,'same');
f_Sy = conv2(im2double(f_r),S_y,'same');
f_S_mag = sqrt(f_Sx.^2 + f_Sy.^2); % magnitude
f_S_theta = atan2d(f_Sy,f_Sx); % direction, theta

min_f_Sx = min(min(f_Sx));
f_Sx_min = abs(ones(size(f_Sx,1),size(f_Sx,2)).*min_f_Sx);
f_Sx_norm = (f_Sx + f_Sx_min);
f_Sx_norm = f_Sx_norm./max(max(f_Sx_norm));
f_Sx_image = uint8(255.*f_Sx_norm);

min_f_Sy = min(min(f_Sy));
f_Sy_min = abs(ones(size(f_Sy,1),size(f_Sy,2)).*min_f_Sy);
f_Sy_norm = (f_Sy + f_Sy_min);
f_Sy_norm = f_Sy_norm./max(max(f_Sy_norm));
f_Sy_image = uint8(255.*f_Sy_norm);

min_f_S_theta = min(min(f_S_theta));
f_S_theta_min = abs(ones(size(f_S_theta,1),size(f_S_theta,2)).*min_f_S_theta);
f_S_theta_norm = (f_S_theta + f_S_theta_min);
f_S_theta_norm = f_S_theta_norm./max(max(f_S_theta_norm));
f_S_theta_image = uint8(255.*f_S_theta_norm);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%% Prewitt Gradient %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
P_x= [1 ,0 ,-1; 1,0,-1; 1, 0 ,-1]; %Horizontal Gradient
P_y= [1,1,1; 0,0, 0; -1, -1 ,-1]; %Vertical Gradient

f_Px = conv2(im2double(f_r),P_x,'same');
f_Py = conv2(im2double(f_r),P_y,'same');
f_P_mag = sqrt(f_Px.^2 + f_Py.^2); % magnitude
f_P_theta = atan2d(f_Py,f_Px); % direction, theta

min_f_Px = min(min(f_Px));
f_Px_min = abs(ones(size(f_Px,1),size(f_Px,2)).*min_f_Px);
f_Px_norm = (f_Px + f_Px_min);
f_Px_norm = f_Px_norm./max(max(f_Px_norm));
f_Px_image = uint8(255.*f_Px_norm);

min_f_Py = min(min(f_Py));
f_Py_min = abs(ones(size(f_Py,1),size(f_Py,2)).*min_f_Py);
f_Py_norm = (f_Py + f_Py_min);
f_Py_norm = f_Py_norm./max(max(f_Py_norm));
f_Py_image = uint8(255.*f_Py_norm);

min_f_P_theta = min(min(f_P_theta));
f_P_theta_min = abs(ones(size(f_P_theta,1),size(f_P_theta,2)).*min_f_P_theta);
f_P_theta_norm = (f_P_theta + f_P_theta_min);
f_P_theta_norm = f_P_theta_norm./max(max(f_P_theta_norm));
f_P_theta_image = uint8(255.*f_P_theta_norm);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%% Random Gradient %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
r_col = rand(3,1);
r_row = r_col';
R_x= [r_col zeros(3,1) -r_col]; %Horizontal Gradient
R_y= [r_row;zeros(1,3);-r_row]; %Vertical Gradient

f_Rx = conv2(im2double(f_r),R_x,'same');
f_Ry = conv2(im2double(f_r),R_y,'same');
f_R_mag = sqrt(f_Rx.^2 + f_Ry.^2); % magnitude
f_R_theta = atan2d(f_Ry,f_Rx); % direction, theta

min_f_Rx = min(min(f_Rx));
f_Rx_min = abs(ones(size(f_Rx,1),size(f_Rx,2)).*min_f_Rx);
f_Rx_norm = (f_Rx + f_Rx_min);
f_Rx_norm = f_Rx_norm./max(max(f_Rx_norm));
f_Rx_image = uint8(255.*f_Rx_norm);

min_f_Ry = min(min(f_Ry));
f_Ry_min = abs(ones(size(f_Ry,1),size(f_Ry,2)).*min_f_Ry);
f_Ry_norm = (f_Ry + f_Ry_min);
f_Ry_norm = f_Ry_norm./max(max(f_Ry_norm));
f_Ry_image = uint8(255.*f_Ry_norm);

min_f_R_theta = min(min(f_R_theta));
f_R_theta_min = abs(ones(size(f_R_theta,1),size(f_R_theta,2)).*min_f_R_theta);
f_R_theta_norm = (f_R_theta + f_R_theta_min);
f_R_theta_norm = f_R_theta_norm./max(max(f_R_theta_norm));
f_R_theta_image = uint8(255.*f_R_theta_norm);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% Quiver Plots %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
q_original = imread('ip_test_image.jpg');
q_n= 28;
q_m= 28;
q_nxm = imresize(q_original,[q_n,q_m]); % nxmx3 RGB image
[ q_r q_g q_b ] = seperate_layers_rgb(q_nxm);


[x,y] = meshgrid (1:size(q_r,1));

q_Sx = conv2(double(q_r), S_x,'same');
q_Sy = conv2(double(q_r), S_y,'same');
q_S_mag = sqrt(q_Sx.^2 + q_Sy.^2); % magnitude
q_S_theta = atan2d(q_Sy,q_Sx); % direction, theta

min_q_S_theta = min(min(q_S_theta));
q_S_theta_min = abs(ones(size(q_S_theta,1),size(q_S_theta,2)).*min_q_S_theta);
q_S_theta_norm = (q_S_theta + q_S_theta_min);
q_S_theta_norm = q_S_theta_norm./max(max(q_S_theta_norm));
q_S_theta_image = uint8(255.*q_S_theta_norm);


q_Px = conv2(double(q_r), P_x,'same');
q_Py = conv2(double(q_r), P_y,'same');
q_P_mag = sqrt(q_Px.^2 + q_Py.^2); % magnitude
q_P_theta = atan2d(q_Py,q_Px); % direction, theta

min_q_P_theta = min(min(q_P_theta));
q_P_theta_min = abs(ones(size(q_P_theta,1),size(q_P_theta,2)).*min_q_P_theta);
q_P_theta_norm = (q_P_theta + q_P_theta_min);
q_P_theta_norm = q_P_theta_norm./max(max(q_P_theta_norm));
q_P_theta_image = uint8(255.*q_P_theta_norm);


q_Rx = conv2(double(q_r), R_x,'same');
q_Ry = conv2(double(q_r), R_y,'same');
q_R_mag = sqrt(q_Rx.^2 + q_Ry.^2); % magnitude
q_R_theta = atan2d(q_Ry,q_Rx); % direction, theta

min_q_R_theta = min(min(q_R_theta));
q_R_theta_min = abs(ones(size(q_R_theta,1),size(q_R_theta,2)).*min_q_R_theta);
q_R_theta_norm = (q_R_theta + q_R_theta_min);
q_R_theta_norm = q_R_theta_norm./max(max(q_R_theta_norm));
q_R_theta_image = uint8(255.*q_R_theta_norm);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%% Subplots for Problems 1-4 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
subplot(3,6,1);
imshow(f_original);
title('f original');
subplot(3,6,2);
imshow(f_r);
title('f r');
subplot(3,6,3);
imshow(f_Sx_image);
title('f Sx');
subplot(3,6,4);
imshow(f_Sy_image);
title('f Sy');
subplot(3,6,5);
imshow(f_S_mag);
title('f S mag');
subplot(3,6,6)
imshow(f_S_theta_image);
title('f S theta');


subplot(3,6,7);
imshow(f_original);
title('f original');
subplot(3,6,8);
imshow(f_r);
title('f r');
subplot(3,6,9);
imshow(f_Px_image);
title('f Px');
subplot(3,6,10);
imshow(f_Py_image);
title('f Py');
subplot(3,6,11);
imshow(f_P_mag);
title('f P mag');
subplot(3,6,12)
imshow(f_P_theta_image);
title('f P theta');


subplot(3,6,13);
imshow(f_original);
title('f original');
subplot(3,6,14);
imshow(f_r);
title('f r');
subplot(3,6,15);
imshow(f_Rx_image);
title('f Rx');
subplot(3,6,16);
imshow(f_Ry_image);
title('f Ry');
subplot(3,6,17);
imshow(f_R_mag);
title('f R mag');
subplot(3,6,18)
imshow(f_R_theta_image);
title('f R theta');
figure;


%%%%%%%%%%%%%%%% Plots for #4 %%%%%%%%%%%%%
subplot(1,4,1);
imshow(q_original);
title('q original');
subplot(1,4,2);
imshow(q_nxm);
title('q nxn');
subplot(1,4,3);
imshow(uint8(q_S_mag));
hold on;
direction = quiver(x,y, q_Sx, q_Sy);
title('Quiver Plot S mag');
subplot(1,4,4);
imshow(q_S_theta_image);
hold on;
direction = quiver(x,y, q_Sx, q_Sy);
title('Quiver Plot S theta');
figure;

subplot(1,4,1);
imshow(q_original);
title('q original');
subplot(1,4,2);
imshow(q_nxm);
title('q nxn');
subplot(1,4,3);
imshow(uint8(q_P_mag));
hold on;
direction = quiver(x,y, q_Px, q_Py);
title('Quiver Plot P mag');
subplot(1,4,4);
imshow(q_P_theta_image);
hold on;
direction = quiver(x,y, q_Px, q_Py);
title('Quiver Plot P theta');
figure;

subplot(1,4,1);
imshow(q_original);
title('q original');
subplot(1,4,2);
imshow(q_nxm);
title('q nxn');
subplot(1,4,3);
imshow(uint8(q_R_mag));
hold on;
direction = quiver(x,y, q_Rx, q_Ry);
title('Quiver Plot R mag');
subplot(1,4,4);
imshow(q_R_theta_image);
hold on;
direction = quiver(x,y, q_Rx, q_Ry);
title('Quiver Plot R theta');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%% Errors %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
error_SP = abs(f_S_mag - f_P_mag);
error_SR = abs(f_S_mag - f_R_mag);
error_PR = abs(f_P_mag - f_R_mag);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%






