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

n0=m-1;
n1=50;
n2=20;
n3=1;

percent_train=0.7;
num_train=round(num_data*percent_train);
num_test=num_data-num_train;


eta=0.008;
eta_alpha = 0.001;
eta_bias = 0.001;
epoch=200;
a=-1;
b=+1;

w1=unifrnd(a,b,[n1 n0]);
w1b=unifrnd(a,b,[1 1]);
Alpha1 = unifrnd(a,b,[n1 1]);
Beta1 = unifrnd(a,b,[n1 1]);
Gama1 = unifrnd(a,b,[n1 1]);
Delta1 = unifrnd(a,b,[n1 1]);
o1=zeros(n1,1);
net1=zeros(n1,1);

w2=unifrnd(a,b,[n2 n1]);
w2b=unifrnd(a,b,[1 1]);
Alpha2 = unifrnd(a,b,[n2 1]);
Beta2 = unifrnd(a,b,[n2 1]);
Gama2 = unifrnd(a,b,[n2 1]);
Delta2 = unifrnd(a,b,[n2 1]);
o2=zeros(n2,1);
net2=zeros(n2,1);

w3=unifrnd(a,b,[n3 n2]);
w3b=unifrnd(a,b,[1 1]);
Alpha3 = unifrnd(a,b,[n3 1]);
Beta3 = unifrnd(a,b,[n3 1]);
Gama3 = unifrnd(a,b,[n3 1]);
Delta3 = unifrnd(a,b,[n3 1]);
o3=zeros(n3,1);
net3=zeros(n3,1);

error_train=zeros(num_train,1);
error_test=zeros(num_test,1);

output_train=zeros(num_train,1);
output_test=zeros(num_test,1);

mse_train=zeros(epoch,1);
mse_test=zeros(epoch,1);

for i=1:epoch
    for j=1:num_train
        input=data(j,1:n0);
        target=data(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3;
%         o3=net3;
        
        error_train(j)=target-o3;
        if net1>0
            A=diag(Alpha1.*(exp(-net1)./((1+exp(-net1))'*(1+exp(-net1)))) + Beta1.*(4*exp(-2*net1)./((1+exp(-2*net1))'*(1+exp(-2*net1)))) + Gama1 + Delta1);
        else 
            A=diag(Alpha1.*(exp(-net1)./((1+exp(-net1))'*(1+exp(-net1)))) + Beta1.*(4*exp(-2*net1)./((1+exp(-2*net1))'*(1+exp(-2*net1)))) + Delta1);
        end
            
        if net2>0
            B=diag(Alpha2.*(exp(-net2)./((1+exp(-net2))'*(1+exp(-net2)))) + Beta2.*(4*exp(-2*net2)./((1+exp(-2*net2))'*(1+exp(-2*net2)))) + Gama2 + Delta2);
        else
            B=diag(Alpha2.*(exp(-net2)./((1+exp(-net2))'*(1+exp(-net2)))) + Beta2.*(4*exp(-2*net2)./((1+exp(-2*net2))'*(1+exp(-2*net2)))) + Delta2);
        end
            
        if net3>0
            C=diag(Alpha3.*(exp(-net3)./((1+exp(-net3))'*(1+exp(-net3)))) + Beta3.*(4*exp(-2*net3)./((1+exp(-2*net3))'*(1+exp(-2*net3)))) + Gama3 + Delta3);
            C=diag(1);
        else
            C=diag(Alpha3.*(exp(-net3)./((1+exp(-net3))'*(1+exp(-net3)))) + Beta3.*(4*exp(-2*net3)./((1+exp(-2*net3))'*(1+exp(-2*net3)))) + Delta3);
            C=diag(1);
        end

        w1=w1-eta*error_train(j)*-1*(C*w3*B*w2*A)'*input;
        w2=w2-eta*error_train(j)*-1*(C*w3*B)'*o1';
        w3=w3-eta*error_train(j)*-1*C'*o2';
        w3b = w3b - eta_bias*error_train(j)*-1*C'*1;
        w2b = w2b - eta_bias*error_train(j)*-1*(C*w3*B)'*1;
        w1b = w1b - eta_bias*error_train(j)*-1*(C*w3*B*w2*A)'*1;

        Alpha1 = Alpha1 - eta_alpha*error_train(j)*-1*(C*w3*B*w2)'.*logsig(net1);
        Alpha2 = Alpha2 - eta_alpha*error_train(j)*-1*(C*w3)'.*logsig(net2);
        Alpah3 = Alpha3 - eta_alpha*error_train(j)*-1*logsig(net3);

        Beta1 = Beta1 - eta_alpha*error_train(j)*-1*(C*w3*B*w2)'.*tansig(net1);
        Beta2 = Beta2 - eta_alpha*error_train(j)*-1*(C*w3)'.*tansig(net2);
        Beta3 = Beta3 - eta_alpha*error_train(j)*-1*tansig(net3);

        Gama1 = Gama1 - eta_alpha*error_train(j)*-1*(C*w3*B*w2)'.*max(net1,0);
        Gama2 = Gama2 - eta_alpha*error_train(j)*-1*(C*w3)'.*max(net2,0);
        Gama3 = Gama3 - eta_alpha*error_train(j)*-1*max(net3,0);

        Delta1 = Delta1 - eta_alpha*error_train(j)*-1*(C*w3*B*w2)'.*net1;
        Delta2 = Delta2 - eta_alpha*error_train(j)*-1*(C*w3)'.*net2;
        Delta3 = Delta3 - eta_alpha*error_train(j)*-1*net3;
    end
    
    for j=1:num_train
        input=data(j,1:n0);
        target=data(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3;
%         o3=net3;
        output_train(j)=o3;
        error_train(j)=target-o3;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1+num_train:num_test+num_train
        input=data(j,1:n0);
        target=data(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3;
%         o3=net3;
        output_test(j-num_train)=o3;
        error_test(j-num_train)=target-o3;    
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


