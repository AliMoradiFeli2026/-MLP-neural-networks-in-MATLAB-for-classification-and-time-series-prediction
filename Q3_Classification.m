clear
clc
close all

data=readmatrix('Classification\classification-iris.xlsX');
for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

n=size(data,1);
m=size(data,2);

n0=m-1;
n1=40;
n2=20;
n3=1;

rate_train=0.7;
data_train=[];
data_test=[];
for i=1:3
    index=find(data(:,n0+1)==i);
    num_train_class=round(numel(index)*rate_train);
    num_test_class=numel(index)-num_train_class;
    data_train=[data_train; data(index(1:num_train_class),:)];%#ok
    data_test=[data_test; data(index(num_train_class+1:end),:)];%#ok
end

eta=0.0001;
eta_alpha = 0.001;
eta_bias = 0.001;
epoch=100;
a=-1;
b=+1;

num_train=size(data_train,1);
num_test=size(data_test,1);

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
     data_train=data_train(randperm(num_train),:);
    for j=1:2
        input=data_train(j,1:n0);
        target=data_train(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=round(Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3);
%         o3=round(net3);
        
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
        input=data_train(j,1:n0);
        target=data_train(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=round(Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3);
%         o3=round(net3);        
        output_train(j)=o3;
        error_train(j)=target-o3;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1:num_test
        input=data_test(j,1:n0);
        target=data_test(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(net1)+Beta1.*tansig(net1)+Gama1.*max(net1,0)+Delta1.*net1;
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(net2)+Beta2.*tansig(net2)+Gama2.*max(net2,0)+Delta2.*net2;
        net3=w3*o2 + w3b;
        o3=round(Alpha3.*logsig(net3)+Beta3.*tansig(net3)+Gama3.*max(net3,0)+Delta3.*net3);
%         o3=round(net3);        
        output_test(j)=o3;
        error_test(j)=target-o3;
    end
    
    mse_test(i)=mse(error_test);
    
    figure(1);
    subplot(2,2,1),plot(data_train(:,n0+1),'-sr');
    hold on;
    subplot(2,2,1),plot(output_train,'-*b');
    hold off;
    
    subplot(2,2,3),plot(data_test(:,n0+1),'-sr');
    hold on;
    subplot(2,2,3),plot(output_test,'-*b');
    hold off;
    
    subplot(2,2,2),plot(mse_train(1:i),'-r');
    subplot(2,2,4),plot(mse_test(1:i),'-r');
    
    %     subplot(2,2,2)
    %     subplot(2,2,3)
    %     subplot(2,2,4)
    
        pause(0.5);
end

mse_test=max(mse_test)
mse_train=max(mse_train)

otuput_test_nn=output_test;
otuput_test_target=data_test(:,n0+1);


number_test1=num_test;
d_t1=zeros(number_test1,2);
d_t2=zeros(number_test1,2);

for i=1:number_test1
    if(otuput_test_target(i)==0)
        d_t1(i,:)=[1 0];
    end
    if(otuput_test_target(i)==1)
        d_t1(i,:)=[0 1];
    end
end

for i=1:number_test1
    if(otuput_test_nn(i)==0)
        d_t2(i,:)=[1 0];
    end
    if(otuput_test_nn(i)==1)
        d_t2(i,:)=[0 1];
    end
end

figure(5);
plotconfusion(d_t1',d_t2');

otuput_train_nn=output_train;
otuput_train_target=data_train(:,n0+1);


number_train=num_train;
d_t1=zeros(number_train,2);
d_t2=zeros(number_train,2);

for i=1:number_train
    if(otuput_train_target(i)==0)
        d_t1(i,:)=[1 0];
    end
    if(otuput_train_target(i)==1)
        d_t1(i,:)=[0 1];
    end
end

for i=1:number_train
    if(otuput_train_nn(i)==0)
        d_t2(i,:)=[1 0];
    end
    if(otuput_train_nn(i)==1)
        d_t2(i,:)=[0 1];
    end
end

figure(6);
plotconfusion(d_t1',d_t2');
