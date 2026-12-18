clear
clc;
close

data=readmatrix('Time-series\ECG Datasets.xlsx');
num_data=size(data,1);

n=size(data,1);
m=size(data,2);

n1=m-1;
n2=40;
n3=25;
n4=15;
n5=1;
percent_train=0.7;
num_train=round(num_data*percent_train);
num_test=num_data-num_train;

for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

eta=0.0009;
eta_bias = 0.00001;
epoch=150;
a=-1;
b=+1;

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


mse_train=zeros(1,epoch);
mse_test=zeros(1,epoch);
%%%LeakyRelu
for i=1:epoch
    for j=1:num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        o1=max(0.01*net1, net1);
        net2=w2*o1 + w2b;
        o2=max(0.01*net2, net2);
        net3=w3*o2 + w3b;
        o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;     
        o4=net4;

        error_train(j)=target-o4;

        if net1>0
            A = diag(1);
        else 
            A = diag(0.01);
        end
            
        if net2>0
            B = diag(1);
        else
            B = diag(0.01);
        end
            
        if net3>0
            C = diag(1);
        else
            C = diag(0.01);
        end

        D = diag(1);

        w1=w1-eta*error_train(j)*-1*1*(D*w4*C*w3*B*w2*A)'*input;
        w2=w2-eta*error_train(j)*-1*1*(D*w4*C*w3*B)'*o1';
        w3=w3-eta*error_train(j)*-1*1*(D*w4*C)'*o2';
        w4=w4-eta*error_train(j)*-1*1*D*o3';

        w1b = w1b - eta_bias*error_train(j)*-1*(D*w4*C*w3*B*w2*A)'*1;
        w2b = w2b - eta_bias*error_train(j)*-1*(D*w4*C*w3*B)'*1;
        w3b = w3b - eta_bias*error_train(j)*-1*(D*w4*C)'*1;
        w4b = w4b - eta_bias*error_train(j)*-1*1*D*1;
     
    end
    
    for j=1:num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        o1=max(0.01*net1, net1);
        net2=w2*o1 + w2b;
        o2=max(0.01*net2, net2);
        net3=w3*o2 + w3b;
        o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;     
        o4=net4;
        output_train(j)=o4;
        error_train(j)=target-o4;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1+num_train:num_test+num_train
        input=data(j,1:n1);
        target=data(j,1+n1);
        net1=w1*input' + w1b;
        o1=max(0.01*net1, net1);
        net2=w2*o1 + w2b;
        o2=max(0.01*net2, net2);
        net3=w3*o2 + w3b;
        o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;     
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