function [Beta, HiddenBeta] = backward_pass(Weights2, Hidden, Out, Desired)
% Step 2: backward pass for one example (with the old weights, because the
% error came from them)
%   Beta       - beta of the output unit
%   HiddenBeta - betas of the hidden units [y1; y2; y3]

% Output unit first, because the hidden betas need it
Beta = output_beta(Desired, Out);

% Hidden units: Weights2(h) is the weight from hidden unit h to Out
NHIDDENS = length(Hidden);
HiddenBeta = zeros(NHIDDENS,1);
for h = 1:NHIDDENS
    HiddenBeta(h) = hidden_beta(Hidden(h), Beta, Weights2(h));
end
end


function b = output_beta(t, Out)
% Beta of the output unit. The output is linear so its derivative is 1:
% beta_Out = (t - Out)*1
b = (t - Out)*1;
end

function b = hidden_beta(y, BetaOut, wOut)
% Beta of a sigmoid hidden unit: y(1-y) * beta_Out * (its weight to Out)
% y(1-y) is the derivative of the sigmoid. There is only one output unit, so
% there is only one beta coming back and no sum.
b = y*(1.0 - y)*BetaOut*wOut;
end
