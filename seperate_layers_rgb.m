%%%%%%%%%%%%%%%%%%%%Seperate the three layers, RGB%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%into three seperate arrays f_r,f_g and f_b %%%%%%%%%%%%%%%%%%%%%
function [ f_r f_g f_b ] = seperate_layers_rgb(f_nxm)
f_r = f_nxm(:,:,1);
f_g = f_nxm(:,:,2);
f_b = f_nxm(:,:,3);
endfunction
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
