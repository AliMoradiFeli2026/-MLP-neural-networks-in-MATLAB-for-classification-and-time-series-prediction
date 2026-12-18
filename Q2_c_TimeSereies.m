clear
clc
close all

data=readmatrix('Time-series\ECG Datasets.xlsx');
num_data=size(data,1);

for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

n=size(data,1);
m=size(data,2);

n1=m-1;
n2=100;
n3=50;
n4=20;
n5=1;

eta=0.00001;
epoch=100;
a=-1;
b=+1;

beta1=0.9;
beta2=0.999;
ep=1e-7;
percent_train=0.7;

num_train=round(num_data*percent_train);
num_test=num_data-num_train;

V_w1 = 0;
V_w2 = 0;
V_w3 = 0;  
V_w4 = 0;
V_w1b = 0;
V_w2b = 0;
V_w3b = 0;  
V_w4b = 0;

S_w1 = 0;
S_w2 = 0;
S_w3 = 0;
S_w4 = 0;
S_w1b = 0;
S_w2b = 0;
S_w3b = 0;
S_w4b = 0;

w1=unifrnd(a,b,[n2 n1]);
w1b=unifrnd(a,b,[1 1]);
o1=zeros(n2,1);
net1=zeros(n2,1);

w2=unifrnd(a,b,[n3 n2]);
w2b=unifrnd(a,b,[1 1]);
o2=zeros(n3,1);
net2=zeros(n3,1);

w3=unifrnd(a,b,[n4 n3]);
w3b=unifrnd(a,b,[1 1]);
o3=zeros(n4,1);
net3=zeros(n4,1);

w4=unifrnd(a,b,[n5 n4]);
w4b=unifrnd(a,b,[1 1]);
o4=zeros(n5,1);
net4=zeros(n5,1);

error_train=zeros(num_train,1);
error_test=zeros(num_test,1);

output_train=zeros(num_train,1);
output_test=zeros(num_test,1);

mse_train=zeros(epoch,1);
mse_test=zeros(epoch,1);

for i=1:epoch
    for j=1:num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        o4=net4;

        error_train(j)=target-o4;
        
        %%%Relu
%         if net1>0
%             A = diag(1);
%         else 
%             A = 0;
%         end
%             
%         if net2>0
%             B = diag(1);
%         else
%             B = 0;
%         end
%             
%         if net3>0
%             C = diag(1);
%         else
%             C = 0;
%         end
% 
%         D = diag(1);


        %%%logsig
        A=diag(o1.*(1-o1));
        B=diag(o2.*(1-o2));
        C=diag(o3.*(1-o3));
        D = diag(1);

        %%%tansig
%         A=diag(1 - o1.^2);
%         B=diag(1 - o2.^2);
%         C=diag(1 - o3.^2);
%         D = diag(1);

        %%%LeakyRelu
%         if net1>0
%             A = diag(1);
%         else 
%             A = diag(0.01);
%         end
%             
%         if net2>0
%             B = diag(1);
%         else
%             B = diag(0.01);
%         end
%             
%         if net3>0
%             C = diag(1);
%         else
%             C = diag(0.01);
%         end
% 
%         D = diag(1);

        % Backward pass to calculate gradients
        dE_dw1 = error_train(j)*-1*1*(D*w4*C*w3*B*w2*A)'*input;   
        dE_dw2 = error_train(j)*-1*1*(D*w4*C*w3*B)'*o1'; 
        dE_dw3 = error_train(j)*-1*1*(D*w4*C)'*o2';
        dE_dw4 = error_train(j)*-1*1*D*o3'; 
        dE_dw4b = error_train(j)*-1*1*D*1;
        dE_dw3b = error_train(j)*-1*(D*w4*C)'*1;
        dE_dw2b = error_train(j)*-1*(D*w4*C*w3*B)'*1;
        dE_dw1b = error_train(j)*-1*(D*w4*C*w3*B*w2*A)'*1;  

        % Update velocity and momentum
        V_w1 = beta1*V_w1 + (1-beta1)*dE_dw1;  
        S_w1 = beta2*S_w1 + (1-beta2)*(dE_dw1).^2;
        V_w1b = beta1*V_w1b + (1-beta1)*dE_dw1b;  
        S_w1b = beta2*S_w1b + (1-beta2)*(dE_dw1b).^2;

        V_w2 = beta1*V_w2 + (1-beta1)*dE_dw2;
        S_w2 = beta2*S_w2 + (1-beta2)*(dE_dw2).^2;   
        V_w2b = beta1*V_w2b + (1-beta1)*dE_dw2b;
        S_w2b = beta2*S_w2b + (1-beta2)*(dE_dw2b).^2;

        V_w3 = beta1*V_w3 + (1-beta1)*dE_dw3;
        S_w3 = beta2*S_w3 + (1-beta2)*(dE_dw3).^2;
        V_w3b = beta1*V_w3b + (1-beta1)*dE_dw3b;
        S_w3b = beta2*S_w3b + (1-beta2)*(dE_dw3b).^2;

        V_w4 = beta1*V_w4 + (1-beta1)*dE_dw4;
        S_w4 = beta2*S_w4 + (1-beta2)*(dE_dw4).^2;        
        V_w4b = beta1*V_w4b + (1-beta1)*dE_dw4b;
        S_w4b = beta2*S_w4b + (1-beta2)*(dE_dw4b).^2;

        % Bias correction 
        V_hat_w1 = V_w1/(1-beta1^j);
        V_hat_w2 = V_w2/(1-beta1^j);
        V_hat_w3 = V_w3/(1-beta1^j); 
        V_hat_w4 = V_w4/(1-beta1^j);
        V_hat_w1b = V_w1b/(1-beta1^j);
        V_hat_w2b = V_w2b/(1-beta1^j);
        V_hat_w3b = V_w3b/(1-beta1^j);
        V_hat_w4b = V_w4b/(1-beta1^j);

        S_hat_w1 = S_w1/(1-beta2^j); 
        S_hat_w2 = S_w2/(1-beta2^j);
        S_hat_w3 = S_w3/(1-beta2^j);
        S_hat_w4 = S_w4/(1-beta2^j);
        S_hat_w1b = S_w1b/(1-beta2^j); 
        S_hat_w2b = S_w2b/(1-beta2^j);
        S_hat_w3b = S_w3b/(1-beta2^j);
        S_hat_w4b = S_w4b/(1-beta2^j);
    
        % Weight updates
        w1 = w1 - (eta ./ sqrt(S_hat_w1) + ep) .* V_hat_w1;   
        w2 = w2 - (eta ./ sqrt(S_hat_w2) + ep) .* V_hat_w2;
        w3 = w3 - (eta ./ sqrt(S_hat_w3) + ep) .* V_hat_w3;
        w4 = w4 - (eta ./ sqrt(S_hat_w4) + ep) .* V_hat_w4; 
        w1b = w1b - (eta ./ sqrt(S_hat_w1b) + ep) .* V_hat_w1b;   
        w2b = w2b - (eta ./ sqrt(S_hat_w2b) + ep) .* V_hat_w2b;
        w3b = w3b - (eta ./ sqrt(S_hat_w3b) + ep) .* V_hat_w3b;
        w4b = w4b - (eta ./ sqrt(S_hat_w4b) + ep) .* V_hat_w4b;   
   
    end
    
    for j=1:num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        o4=net4;

        output_train(j)=o4;
        error_train(j)=target-o4;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1+num_train:num_test+num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        o4=net4;

        output_test(j-num_train)=o4;
        error_test(j-num_train)=target-o4;
    end
    
    mse_test(i)=mse(error_test);
    
    figure(1);
    subplot(2,2,1),plot(data(1:num_train,4));
    hold on;
    plot(output_train,'r','linewidth',1);
    hold off;
    xlabel('Train Data');
    ylabel('Output');

    subplot(2,2,2),semilogy(mse_train(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse train');
    
    subplot(2,2,3),plot(data(num_train+1:num_test+num_train,4));
    hold on;
    plot(output_test,'r','linewidth',1);
    hold off;
    xlabel('Test Data');
    ylabel('Output');
    
    subplot(2,2,4),semilogy(mse_test(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse test');
    
end

figure(2);
plotregression(data(1:num_train,4),output_train);
title('Regression Train');

figure(3);
plotregression(data(num_train+1:num_data,4),output_test);
title('Regression Test');

mse_train_result = mse_train(epoch)
mse_test_result = mse_test(epoch)