function [Hidden, Inputs2, Out] = forward_pass(Weights1, Weights2, Inputs1)
% Step 1: forward pass for one example
%   Hidden  - outputs of the hidden units [y1; y2; y3]
%   Inputs2 - everything that goes into Out [y1; y2; y3; x1; x2]
%   Out     - output of the network

% Hidden units: net input, then sigmoid
NHIDDENS = size(Weights1,1);
Hidden = zeros(NHIDDENS,1);
for h = 1:NHIDDENS
    NetIn1 = net_input(Weights1(h,:), Inputs1);
    Hidden(h) = sigmoid(NetIn1);
end

% Output unit: net input only (summation unit, no sigmoid)
% x1 and x2 also go straight to Out (w2, w5), so they are added to its inputs
Inputs2 = [Hidden; Inputs1];
NetIn2 = net_input(Weights2, Inputs2);
Out = NetIn2;
end


function s = net_input(w, x)
% Net input of a unit: s = sum of w(i)*x(i)
s = 0;
for i = 1:length(x)
    s = s + w(i)*x(i);
end
end

function y = sigmoid(s)
% Sigmoid activation: y = 1/(1+e^-s)
y = 1.0/(1.0 + exp(-s));
end
