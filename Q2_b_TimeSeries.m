clc
clear
close all

data=readmatrix('Time-series\ECG Datasets.xlsx');
num_data=size(data,1);

for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

percent_train=0.7;
num_train=round(num_data*percent_train);
num_test=num_data-num_train;

n1=3;
n2=50;
n3=40;
n4=20;
n5=1;

eta=0.001;
eta_bias = 0.001;

epoch=100;
mse_train=zeros(1,epoch);
mse_test=zeros(1,epoch);

a=-1;
b=1;

w1=unifrnd(a,b,[n2 n1]);
w1b=unifrnd(a,b,[1 1]);
net1=zeros(n2,1);
o1=zeros(n2,1);
pw1=zeros(n2,n1);
pw1b=zeros(1, 1);

w2=unifrnd(a,b,[n3 n2]);
w2b=unifrnd(a,b,[1 1]);
net2=zeros(n3,1);
o2=zeros(n3,1);
pw2=zeros(n3,n2);
pw2b=zeros(1, 1);

w3=unifrnd(a,b,[n4 n3]);
w3b=unifrnd(a,b,[1 1]);
net3=zeros(n4,1);
o3=zeros(n4,1);
pw3=zeros(n4,n3);
pw3b=zeros(1, 1);

w4=unifrnd(a,b,[n5 n4]);
w4b=unifrnd(a,b,[1 1]);
net4=zeros(n5,1);
o4=zeros(n5,1);
pw4=zeros(n5,n4);
pw4b=zeros(1, 1);

w_par=zeros(num_train,n2*n1+n3*n2+n4*n3+n5*n4);
w_parb = zeros(num_train, n2+n3+n4+n5);
I=eye(n2*n1+n3*n2+n4*n3+n5*n4);
Ib = eye(n2+n3+n4+n5);

for t=1:epoch
    error=zeros(1,num_train);
    for i=1:num_train
        input=data(i,1:3);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%tansig
        o1=tansig(net1);
        o2=tansig(net2);
        o3=tansig(net3);

        %%%logsig
        o4=logsig(net4);

        target=data(i,4);
        error(i)=target-o4;

        %%%tansig
        A=diag(1 - o1.^2);
        B=diag(1 - o2.^2);
        C=diag(1 - o3.^2);

        %%%logsig
        D = diag(o4.*(1-o4));

        pw1=1*(w4*C*w3*B*w2*A)'*input;
        pw2=-1*(w4*C*w3*B)'*o1';
        pw3=-1*(w4*C)'*o2';
        pw4=-1*1*o3';
        pw4b = -1*1;
        pw3b = -1*(w4*C)'*1;
        pw2b = -1*(w4*C*w3*B)'*1;
        pw1b = -1*(w4*C*w3*B*w2*A)'*1;
        
        a=reshape(pw1,numel(pw1),1)';
        b=reshape(pw2,numel(pw2),1)';
        c=reshape(pw3,numel(pw3),1)';
        d=reshape(pw4,numel(pw4),1)';
        e = pw1b';
        f = pw2b';
        g = pw3b';
        h = pw4b';
        w_par(i,:)=[a b c d];
        w_parb(i, :) = [e f g h];
    end
    
    a1=reshape(w1,numel(w1),1)';
    b1=reshape(w2,numel(w2),1)';
    c1=reshape(w3,numel(w3),1)';
    d1=reshape(w4,numel(w4),1)';
    e1 = reshape(w1b, [1, 1])';
    f1 = reshape(w2b, [1, 1])';
    g1 = reshape(w3b, [1, 1])';
    h1 = reshape(w4b, [1, 1])';

    w_par1=[a1 b1 c1 d1];
    w_parb1=[e1*ones(1, n2) f1*ones(1, n3) g1*ones(1, n4) h1*ones(1, n5)];

    miu = 1; %* ( error * error');
    w_par1  = ( w_par1' - inv( w_par' * w_par + miu * I) * w_par' * error')';
    w_parb1  = ( w_parb1' - inv( w_parb' * w_parb + miu * Ib) * w_parb' * error')';

    a2=w_par1(1:numel(w1));
    b2=w_par1(numel(w1)+1:numel(w1)+numel(w2));
    c2=w_par1(numel(w2)+numel(w1)+1:numel(w2)+numel(w1)+numel(w3));
    d2=w_par1(numel(w3)+numel(w2)+numel(w1)+1:numel(w2)+numel(w1)+numel(w3)+numel(w4));
    e2 = w_parb1(1:n2);
    f2 = w_parb1(n2+1:n3);
    g2 = w_parb1(n3+1:n4);
    h2 = w_parb1(n4+1:n5);

    w1=reshape(a2,n2,n1);
    w2=reshape(b2,n3,n2);
    w3=reshape(c2,n4,n3);
    w4=reshape(d2,n5,n4);

    error_train=zeros(1,num_train);
    output_train=zeros(1,num_train);
    for i=1:num_train
        input=data(i,1:3);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%tansig
        o1=tansig(net1);
        o2=tansig(net2);
        o3=tansig(net3);

        %%%logsig
        o4=logsig(net4);

        target=data(i,4);
        output_train(i)=o4;
        error_train(i)=target-o4;
    end
    mse_train(t)=mse(error_train);
    
    error_test=zeros(1,num_test);
    output_test=zeros(1,num_test);
    for i=1:num_test
        input=data(num_train+i,1:3);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%tansig
        o1=tansig(net1);
        o2=tansig(net2);
        o3=tansig(net3);

        %%%logsig
        o4=logsig(net4);
        
        target=data(num_train+i,4);
        output_test(i)=o4;
        error_test(i)=target-o4;
        
    end
    mse_test(t)=mse(error_test);
    
    figure(1);
    subplot(2,2,1),plot(data(1:num_train,4));
    hold on;
    plot(output_train,'r','linewidth',1);
    hold off;
    xlabel('Train Data');
    ylabel('Output');
    
    subplot(2,2,2),semilogy(mse_train(1:t));
    hold off;
    xlabel('Epoch');
    ylabel('mse train');
    
    subplot(2,2,3),plot(data(num_train+1:num_data,4));
    hold on;
    plot(output_test,'r','linewidth',1);
    hold off;
    xlabel('Test Data');
    ylabel('Output');
    
    subplot(2,2,4),semilogy(mse_test(1:t));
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




