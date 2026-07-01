clc;
clear all;

L = csvread('test_function_left_area_seq.csv');
R = csvread('test_function_right_area_seq.csv');
M = csvread('test_function_midpoint_area_seq.csv');
T = csvread('test_function_trap_area_seq.csv');

subplot(1,4,1)
plot(L(:,1),L(:,5),'bo');
subplot(1,4,2)
plot(R(:,1),R(:,5),'ro');
subplot(1,4,3)
plot(M(:,1),M(:,5),'go');
subplot(1,4,4)
plot(T(:,1),T(:,5),'co');