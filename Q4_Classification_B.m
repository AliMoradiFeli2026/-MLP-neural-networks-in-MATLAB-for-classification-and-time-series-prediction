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
n1=50;
n2=50;
n3=1;

rate_train=0.7;
data_train=[];
data_test=[];
for i=1:4
    index=find(data(:,n0+1)==i);
    num_train_class=round(numel(index)*rate_train);
    num_test_class=numel(index)-num_train_class;
    data_train=[data_train; data(index(1:num_train_class),:)];%#ok
    data_test=[data_test; data(index(num_train_class+1:end),:)];%#ok
end

eta=0.0001;
beta = 0.9;
eta_alpha = 0.001;
eta_Theta = 0.001;
eta_bias = 0.001;
max_epoch=100;
a=-1;
b=+1;

num_train=size(data_train,1);
num_test=size(data_test,1);

V_w1 = 0;
V_w2 = 0;
V_w3 = 0;
V_w1b = 0;
V_w2b = 0;
V_w3b = 0;
V_Alpha1 = 0;
V_Alpha2 = 0;
V_Alpha3 = 0;
V_Beta1 = 0;
V_Beta2 = 0;
V_Beta3 = 0;
V_Gama1 = 0;
V_Gama2 = 0;
V_Gama3 = 0;
V_Delta1 = 0;
V_Delta2 = 0;
V_Delta3 = 0;
V_Theta1_1 = 0;
V_Theta2_1 = 0;
V_Theta3_1 = 0;
V_Theta4_1 = 0;
V_Theta1_2 = 0;
V_Theta2_2 = 0;
V_Theta3_2 = 0;
V_Theta4_2 = 0;
V_Theta1_3 = 0;
V_Theta2_3 = 0;
V_Theta3_3 = 0;
V_Theta4_3 = 0;

w1=unifrnd(a,b,[n1 n0]);
w1b=unifrnd(a,b,[1 1]);
Alpha1 = unifrnd(a,b,[n1 1]);
Beta1 = unifrnd(a,b,[n1 1]);
Gama1 = unifrnd(a,b,[n1 1]);
Delta1 = unifrnd(a,b,[n1 1]);
Theta1_1 = unifrnd(a,b,[n1 1]);
Theta2_1 = unifrnd(a,b,[n1 1]);
Theta3_1 = unifrnd(a,b,[n1 1]);
Theta4_1 = unifrnd(a,b,[n1 1]);
o1=zeros(n1,1);
net1=zeros(n1,1);

w2=unifrnd(a,b,[n2 n1]);
w2b=unifrnd(a,b,[1 1]);
Alpha2 = unifrnd(a,b,[n2 1]);
Beta2 = unifrnd(a,b,[n2 1]);
Gama2 = unifrnd(a,b,[n2 1]);
Delta2 = unifrnd(a,b,[n2 1]);
Theta1_2 = unifrnd(a,b,[n2 1]);
Theta2_2 = unifrnd(a,b,[n2 1]);
Theta3_2 = unifrnd(a,b,[n2 1]);
Theta4_2 = unifrnd(a,b,[n2 1]);
o2=zeros(n2,1);
net2=zeros(n2,1);

w3=unifrnd(a,b,[n3 n2]);
w3b=unifrnd(a,b,[1 1]);
Alpha3 = unifrnd(a,b,[n3 1]);
Beta3 = unifrnd(a,b,[n3 1]);
Gama3 = unifrnd(a,b,[n3 1]);
Delta3 = unifrnd(a,b,[n3 1]);
Theta1_3 = unifrnd(a,b,[n3 1]);
Theta2_3 = unifrnd(a,b,[n3 1]);
Theta3_3 = unifrnd(a,b,[n3 1]);
Theta4_3 = unifrnd(a,b,[n3 1]);
o3=zeros(n3,1);
net3=zeros(n3,1);

error_train=zeros(num_train,1);
error_test=zeros(num_test,1);

output_train=zeros(num_train,1);
output_test=zeros(num_test,1);

mse_train=zeros(max_epoch,1);
mse_test=zeros(max_epoch,1);

for i=1:max_epoch
     data_train=data_train(randperm(num_train),:);
    for j=1:2
        input=data_train(j,1:n0);
        target=data_train(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(Theta1_1.*net1)+Beta1.*tansig(Theta2_1.*net1)+Gama1.*max(Theta3_1.*net1,0)+Delta1.*(Theta4_1.*net1);
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(Theta1_2.*net2)+Beta2.*tansig(Theta2_2.*net2)+Gama2.*max(Theta3_2.*net2,0)+Delta2.*(Theta4_2.*net2);
        net3=w3*o2 + w3b;
%         o3=round(Alpha3.*logsig(Theta1_3.*net3)+Beta3.*tansig(Theta2_3.*net3)+Gama3.*max(Theta3_3.*net3,0)+Delta3.*(Theta4_3.*net3));
        o3=round(net3);
        
        error_train(j)=target-o3;
        if net1>0
            A=diag(Alpha1.*Theta1_1.*(2*exp(-2*Theta1_1.*net1)./((1+exp(-2*Theta1_1.*net1))'*(1+exp(-2*Theta1_1.*net1)))) + Beta1.*Theta2_1.*(2*2*exp(-2*Theta2_1.*net1)./((1+exp(-2*Theta2_1.*net1))'*(1+exp(-2*Theta2_1.*net1)))) + Gama1.*Theta3_1 + Delta1.*Theta4_1);
        else
            A=diag(Alpha1.*Theta1_1.*(2*exp(-2*Theta1_1.*net1)./((1+exp(-2*Theta1_1.*net1))'*(1+exp(-2*Theta1_1.*net1)))) + Beta1.*Theta2_1.*(2*2*exp(-2*Theta2_1.*net1)./((1+exp(-2*Theta2_1.*net1))'*(1+exp(-2*Theta2_1.*net1)))) + Delta1.*Theta4_1);
        end

        if net2>0
            B=diag(Alpha2.*Theta1_2.*(2*exp(-2*Theta1_2.*net2)./((1+exp(-2*Theta1_2.*net2))'*(1+exp(-2*Theta1_2.*net2)))) + Beta2.*Theta2_2.*(2*2*exp(-2*Theta2_2.*net2)./((1+exp(-2*Theta2_2.*net2))'*(1+exp(-2*Theta2_2.*net2)))) + Gama2.*Theta3_2 + Delta2.*Theta4_2);
        else
            B=diag(Alpha2.*Theta1_2.*(2*exp(-2*Theta1_2.*net2)./((1+exp(-2*Theta1_2.*net2))'*(1+exp(-2*Theta1_2.*net2)))) + Beta2.*Theta2_2.*(2*2*exp(-2*Theta2_2.*net2)./((1+exp(-2*Theta2_2.*net2))'*(1+exp(-2*Theta2_2.*net2)))) + Delta2.*Theta4_2);
        end

        if net3>0
            C=diag(Alpha3.*Theta1_3.*(2*exp(-2*Theta1_3.*net3)./((1+exp(-2*Theta1_3.*net3))'*(1+exp(-2*Theta1_3.*net3)))) + Beta3.*Theta2_3.*(2*2*exp(-2*Theta2_3.*net3)./((1+exp(-2*Theta2_3.*net3))'*(1+exp(-2*Theta2_3.*net3)))) + Gama3.*Theta3_3 + Delta3.*Theta4_3);
            C=diag(1);
        else
            C=diag(Alpha3.*Theta1_3.*(2*exp(-2*Theta1_3.*net3)./((1+exp(-2*Theta1_3.*net3))'*(1+exp(-2*Theta1_3.*net3)))) + Beta3.*Theta2_3.*(2*2*exp(-2*Theta2_3.*net3)./((1+exp(-2*Theta2_3.*net3))'*(1+exp(-2*Theta2_3.*net3)))) + Delta3.*Theta4_3);
            C=diag(1);
        end
        
        V_w1 = beta*V_w1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2*A)'*input;
        V_w2 = beta*V_w2 + (1-beta)*error_train(j)*-1*(C*w3*B)'*o1';
        V_w3 = beta*V_w3 + (1-beta)*error_train(j)*-1*C'*o2';
        V_w1b = beta*V_w1b + (1-beta)*error_train(j)*-1*(C*w3*B*w2*A)'*1;
        V_w2b = beta*V_w2b + (1-beta)*error_train(j)*-1*(C*w3*B)'*1;
        V_w3b = beta*V_w3b + (1-beta)*error_train(j)*-1*C'*1;

        w1=w1-eta*V_w1;
        w2=w2-eta*V_w2;
        w3=w3-eta*V_w3;
        w3b = w3b - eta_bias*V_w3b;
        w2b = w2b - eta_bias*V_w2b;
        w1b = w1b - eta_bias*V_w3b;

        V_Alpha1 = beta*V_Alpha1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*logsig(Theta1_1.*net1);
        V_Alpha2 = beta*V_Alpha2 + (1-beta)*error_train(j)*-1*(C*w3)'.*logsig(Theta1_2.*net2);
        V_Alpha3 = beta*V_Alpha3 + (1-beta)*error_train(j)*-1*logsig(Theta1_3.*net3);
        Alpha1 = Alpha1 - eta_alpha*V_Alpha1;
        Alpha2 = Alpha2 - eta_alpha*V_Alpha2;
        Alpah3 = Alpha3 - eta_alpha*V_Alpha3;

        V_Beta1 = beta*V_Beta1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*tansig(Theta2_1.*net1);
        V_Beta2 = beta*V_Beta2 + (1-beta)*error_train(j)*-1*(C*w3)'.*tansig(Theta2_2.*net2);
        V_Beta3 = beta*V_Beta3 + (1-beta)*error_train(j)*-1*tansig(Theta2_3.*net3);
        Beta1 = Beta1 - eta_alpha*V_Beta1;
        Beta2 = Beta2 - eta_alpha*V_Beta2;
        Beta3 = Beta3 - eta_alpha*V_Beta3;

        V_Gama1 = beta*V_Gama1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*max(Theta3_1.*net1,0);
        V_Gama2 = beta*V_Gama2 + (1-beta)*error_train(j)*-1*(C*w3)'.*max(Theta3_2.*net2,0);
        V_Gama3 = beta*V_Gama3 + (1-beta)*error_train(j)*-1*max(Theta3_3.*net3,0);
        Gama1 = Gama1 - eta_alpha*V_Gama1;
        Gama2 = Gama2 - eta_alpha*V_Gama2;
        Gama3 = Gama3 - eta_alpha*V_Gama3;

        V_Delta1 = beta*V_Delta1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*Theta4_1.*net1;
        V_Delta2 = beta*V_Delta2 + (1-beta)*error_train(j)*-1*(C*w3)'.*Theta4_2.*net2;
        V_Delta3 = beta*V_Delta3 + (1-beta)*error_train(j)*-1*Theta4_3.*net3;
        Delta1 = Delta1 - eta_alpha*V_Delta1;
        Delta2 = Delta2 - eta_alpha*V_Delta2;
        Delta3 = Delta3 - eta_alpha*V_Delta3;
        
        V_Theta1_1 = beta*V_Theta1_1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*Alpha1.*net1.*(2*exp(-2*net1)./((1+exp(-2*net1))'*(1+exp(-2*net1))));
        V_Theta2_1 = beta*V_Theta2_1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*Beta1.*net1.*(2*2*exp(-2*net1)./((1+exp(-2*net1))'*(1+exp(-2*net1))));
        V_Theta3_1 = beta*V_Theta3_1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*Gama1.*net1.*1;
        V_Theta4_1 = beta*V_Theta4_1 + (1-beta)*error_train(j)*-1*(C*w3*B*w2)'.*Delta1.*net1.*1;
        Theta1_1 = Theta1_1 - eta_Theta*V_Theta1_1;
        Theta2_1 = Theta2_1 - eta_Theta*V_Theta2_1;
        Theta3_1 = Theta3_1 - eta_Theta*V_Theta3_1;
        Theta4_1 = Theta4_1 - eta_Theta*V_Theta4_1;

        V_Theta1_2 = beta*V_Theta1_2 + (1-beta)*error_train(j)*-1*(C*w3)'.*Alpha2.*net2.*(2*exp(-2*net2)./((1+exp(-2*net2))'*(1+exp(-2*net2))));
        V_Theta2_2 = beta*V_Theta2_2 + (1-beta)*error_train(j)*-1*(C*w3)'.*Beta2.*net2.*(2*2*exp(-2*net2)./((1+exp(-2*net2))'*(1+exp(-2*net2))));
        V_Theta3_2 = beta*V_Theta3_2 + (1-beta)*error_train(j)*-1*(C*w3)'.*Gama2.*net2.*1;
        V_Theta4_2 = beta*V_Theta4_2 + (1-beta)*error_train(j)*-1*(C*w3)'.*Delta2.*net2.*1;
        Theta1_2 = Theta1_2 - eta_Theta*V_Theta1_2;
        Theta2_2 = Theta2_2 - eta_Theta*V_Theta2_2;
        Theta3_2 = Theta3_2 - eta_Theta*V_Theta3_2;
        Theta4_2 = Theta4_2 - eta_Theta*V_Theta4_2;

        V_Theta1_3 = beta*V_Theta1_3 + (1-beta)*error_train(j)*-1.*Alpha3.*net3.*1;
        V_Theta2_3 = beta*V_Theta2_3 + (1-beta)*error_train(j)*-1.*Beta3.*net3.*1;
        V_Theta3_3 = beta*V_Theta3_3 + (1-beta)*error_train(j)*-1.*Gama3.*net3.*1;
        V_Theta4_3 = beta*V_Theta4_3 + (1-beta)*error_train(j)*-1.*Delta3.*net3.*1;
        Theta1_3 = Theta1_3 - eta_Theta*V_Theta1_3;
        Theta2_3 = Theta2_3 - eta_Theta*V_Theta2_3;
        Theta3_3 = Theta3_3 - eta_Theta*V_Theta3_3;
        Theta4_3 = Theta4_3 - eta_Theta*V_Theta4_3;

    end
    
    for j=1:num_train
        input=data_train(j,1:n0);
        target=data_train(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(Theta1_1.*net1)+Beta1.*tansig(Theta2_1.*net1)+Gama1.*max(Theta3_1.*net1,0)+Delta1.*(Theta4_1.*net1);
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(Theta1_2.*net2)+Beta2.*tansig(Theta2_2.*net2)+Gama2.*max(Theta3_2.*net2,0)+Delta2.*(Theta4_2.*net2);
        net3=w3*o2 + w3b;
%         o3=round(Alpha3.*logsig(Theta1_3.*net3)+Beta3.*tansig(Theta2_3.*net3)+Gama3.*max(Theta3_3.*net3,0)+Delta3.*(Theta4_3.*net3));
        o3=round(net3);
        output_train(j)=o3;
        error_train(j)=target-o3;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1:num_test
        input=data_test(j,1:n0);
        target=data_test(j,1+n0);
        net1=w1*input' + w1b;
        o1=Alpha1.*logsig(Theta1_1.*net1)+Beta1.*tansig(Theta2_1.*net1)+Gama1.*max(Theta3_1.*net1,0)+Delta1.*(Theta4_1.*net1);
        net2=w2*o1 + w2b;
        o2=Alpha2.*logsig(Theta1_2.*net2)+Beta2.*tansig(Theta2_2.*net2)+Gama2.*max(Theta3_2.*net2,0)+Delta2.*(Theta4_2.*net2);
        net3=w3*o2 + w3b;
%         o3=round(Alpha3.*logsig(Theta1_3.*net3)+Beta3.*tansig(Theta2_3.*net3)+Gama3.*max(Theta3_3.*net3,0)+Delta3.*(Theta4_3.*net3));
        o3=round(net3);        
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
