if ~load_existing
    % STATE PATH
    statePath = [
        featureInputLayer(numObservations, 'Normalization', 'none', 'Name', 'observation')
        fullyConnectedLayer(128, 'Name', 'CriticStateFC1')
        reluLayer('Name', 'CriticRelu1')
        fullyConnectedLayer(256, 'Name', 'CriticStateFC3')];
    
    % ACTION PATH
    actionPath = [
        featureInputLayer(actInfo.Dimension(1), 'Normalization', 'none', 'Name', 'action')
        scalingLayer('Name','CriticActionScaling','Scale',1.0/ForceRange)
        fullyConnectedLayer(256, 'Name', 'CriticActionFC1')];
    
    commonPath = [
        concatenationLayer(1,2,'Name','concat')  % concat state+action along feature dim
        fullyConnectedLayer(256,'Name','CriticCommonFC1')
        reluLayer('Name','CriticCommonRelu1')
        fullyConnectedLayer(128,'Name','CriticCommonFC2')
        reluLayer('Name','CriticCommonRelu2')
        fullyConnectedLayer(1,'Name','CriticOutput','BiasInitializer',@(sz)-0.1*ones(sz))];
    
    % Assemble full critic
    criticNetwork = layerGraph(statePath);
    criticNetwork = addLayers(criticNetwork, actionPath);
    criticNetwork = addLayers(criticNetwork, commonPath);
    criticNetwork = connectLayers(criticNetwork, 'CriticStateFC3', 'concat/in1');
    criticNetwork = connectLayers(criticNetwork, 'CriticActionFC1', 'concat/in2');
    criticNetwork = dlnetwork(criticNetwork);

    criticCostNetwork = layerGraph(statePath);
    criticCostNetwork = addLayers(criticCostNetwork,actionPath);
    criticCostNetwork = addLayers(criticCostNetwork,commonPath);

    criticCostNetwork = connectLayers(criticCostNetwork,'CriticStateFC3','concat/in1');
    criticCostNetwork = connectLayers(criticCostNetwork,'CriticActionFC1','concat/in2');
    criticCostNetwork = dlnetwork(criticCostNetwork);

    actorNetwork = [
        featureInputLayer(numObservations, 'Normalization', 'none', 'Name', 'observation')
        fullyConnectedLayer(128, 'Name', 'ActorFC1')
        reluLayer('Name', 'ActorRelu1')
        fullyConnectedLayer(256, 'Name', 'ActorFC2')
        reluLayer('Name', 'ActorRelu2')
        fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'ActorFC4', ...
            'WeightsInitializer', @(sz) 1e-4 * randn(sz))  % Small init!
        tanhLayer('Name', 'ActorTanh')
        scalingLayer('Name', 'ActorScaling', 'Scale', ForceRange)];
    actorNetwork = dlnetwork(actorNetwork);

    actorOptOpt = rlOptimizerOptions('LearnRate',5e-04,'GradientThreshold',inf);
    criticOptOpt = rlOptimizerOptions('LearnRate',5e-04,'GradientThreshold',inf);

    actor = rlContinuousDeterministicActor(actorNetwork,obsInfo,actInfo, ...
        "UseDevice","gpu");
    
    critic = rlQValueFunction(criticNetwork,obsInfo,actInfo,...
        'ObservationInputNames','observation','ActionInputNames','action','UseDevice',"gpu");

    if use_constrained
        criticCost = rlQValueFunction(criticCostNetwork,obsInfo,actInfo,...
            'ObservationInputNames','observation','ActionInputNames','action','UseDevice',"gpu");
    end
    
    criticOptimizer = rlOptimizer(criticOptOpt);    
    actorOptimizer  = rlOptimizer(actorOptOpt);

    agent = rlAdditiveNoisePolicy(actor,"NoiseType","gaussian");
    agent.NoiseOptions.StandardDeviation = ForceRange * 0.15;
    agent.NoiseOptions.VarianceDecayRate = 5e-5;
    agent.SampleTime = Ts;

    replayMemory = rlReplayMemoryCost(obsInfo,actInfo,1e5);

    processExpData.UseCost = use_constrained;
    processExpData.Critic = critic;
    processExpData.TargetCritic = critic;

    if processExpData.UseCost
        criticCostOptOpt = rlOptimizerOptions('LearnRate',5e-04,'GradientThreshold',inf);
        criticCostOptimizer = rlOptimizer(criticCostOptOpt);

        processExpData.CriticCost = criticCost;
        processExpData.TargetCriticCost = criticCost;
        processExpData.CriticCostOptimizer = criticCostOptimizer;
    end

    processExpData.CurrLambda = 0;
    processExpData.K = 1e-3;
    processExpData.d = -Tmin;

    processExpData.Actor = actor;
    processExpData.TargetActor = actor;
    processExpData.ReplayMemory = replayMemory;

    processExpData.CriticOptimizer = criticOptimizer;
    processExpData.ActorOptimizer = actorOptimizer;

    processExpData.MiniBatchSize = 256;
    processExpData.DiscountFactor = 0.99;
    processExpData.TargetSmoothFactor = 1e-2;

    % Accelerated gradient functions
    processExpData.AccelCriticGradFcn = dlaccelerate(@deepCriticGradient);
    processExpData.AccelActorGradFcn  = dlaccelerate(@deepActorGradient);
end

agent.UseNoisyAction = true;
env = rlSimulinkEnvCost(mdl,[mdl,'/RL Agent with Cost']);
maxListSizeGB = 2.0;

trainingOutputLog = [];

plotObj = RLTrainingCurvePlotter();

% Train the policy for the maximum number of episodes
% or until the average reward indicates that the policy
% is sufficiently trained.
for episodeCt = 1:maxEpisodes
    disp(strcat("Running episode ", num2str(episodeCt)));

    % HERE YOU CAN MODIFY ENVIRONMENT PARAMETERS PER EPISODE

    % Run the episode
    out = runEpisode(...
        env,agent,...
        MaxSteps=maxSteps,...
        ProcessExperienceFcn=@processExperienceFcn,...
        ProcessExperienceData=processExpData,...
        LogExperiences=false,...
        CleanupPostSim=false);

    tmpRes.simInfo = out.SimulationInfo;
    tmpRes.episodeInfo = out.AgentData.EpisodeInfo;
    tmpRes.agent = out.AgentData.Agent;
    
    trainingOutputLog{end+1} = tmpRes;    

    % Extract episode information
    % to update the training curves.
    episodeInfo = out.AgentData.EpisodeInfo;

    % Extract updated processExpData for the next episode.
    processExpData = out.AgentData.ProcessExperienceData;
    % Extract the updated policy for the next episode.
    agent = out.AgentData.Agent;

    % Extract critic and actor networks from processExpData.
    critic = processExpData.Critic;

    if processExpData.UseCost
        criticCost = processExpData.CriticCost;
    end

    actor  = processExpData.Actor;

    % Extract the cumulative reward and calculate
    % average reward per step for this episode.
    cumulativeRwd = episodeInfo.CumulativeReward;
    avgRwdPerStep = cumulativeRwd/episodeInfo.StepsTaken;

    % Evaluate q0 from the initial episode observation.
    obs0 = episodeInfo.InitialObservation;
    q0 = evaluate(critic,[obs0,evaluate(actor,obs0,"UseForward","on")]);
    q0 = double(q0{1});

    if processExpData.UseCost
        c0 = evaluate(criticCost,[obs0,evaluate(actor,obs0,"UseForward","on")]);
        c0 = double(c0{1});
    else
        c0 = 0;
    end

    % Update the plot.
    update(plotObj,episodeCt,avgRwdPerStep,cumulativeRwd,q0,c0);

    % Exit training if button pushed.
    if plotObj.StopTraining
        break;
    end
end

% Clean up the environment.
cleanup(env);

function [agent,procExpData] = processExperienceFcn(exp,episodeInfo,agent,procExpData)
    % Append experience to replay memory buffer.
    append(procExpData.ReplayMemory,exp);

    % Keep track of update calls
    if ~isfield(procExpData,"UpdateCount")
        procExpData.UpdateCount = 0;
    end
    procExpData.UpdateCount = procExpData.UpdateCount + 1;

    % Sample a mini-batch of experiences
    miniBatch = sample(procExpData.ReplayMemory, ...
        procExpData.MiniBatchSize,...
        DiscountFactor=procExpData.DiscountFactor,...
        ReturnDlarray=true);

    % Only update every N steps
    N = 2;  % update frequency
    if ~isempty(miniBatch) && mod(procExpData.UpdateCount, N) == 0
        % Update network parameters using the mini-batch.
        [procExpData,actorParams] = learnFcn(procExpData,miniBatch);

        % Update the policy parameters using the actor parameters.
        agent = setLearnableParameters(agent,actorParams);
    end
end

function [processExpData,actorParams] = learnFcn(processExpData,miniBatch)

% Find terminal experiences
doneidx = (miniBatch.IsDone == 1);

% Compute target next actions against next observations
nextAction = getAction(processExpData.TargetActor, miniBatch.NextObservation, UseForward=true);

% -------- Critic Update --------
targetq = miniBatch.Reward;
expectedFutureReturn = getValue(processExpData.TargetCritic, ...
    miniBatch.NextObservation, nextAction, UseForward=true);

targetq(~doneidx) = targetq(~doneidx) + ...
    processExpData.DiscountFactor .* expectedFutureReturn(~doneidx);

% Accelerated critic gradient computation
criticGradient = dlfeval(processExpData.AccelCriticGradFcn, ...
    processExpData.Critic, miniBatch.Observation, miniBatch.Action, targetq);

[processExpData.Critic,processExpData.CriticOptimizer] = update(...
    processExpData.CriticOptimizer,processExpData.Critic,criticGradient);

% -------- Cost Critic Update --------
if processExpData.UseCost
targetqCost = miniBatch.Cost;
    expectedFutureCostReturn = getValue(processExpData.TargetCriticCost, ...
        miniBatch.NextObservation, nextAction, UseForward=true);

    targetqCost(~doneidx) = targetqCost(~doneidx) + ...
        processExpData.DiscountFactor .* expectedFutureCostReturn(~doneidx);

    criticCostGradient = dlfeval(processExpData.AccelCriticGradFcn, ...
        processExpData.CriticCost, miniBatch.Observation, miniBatch.Action, targetqCost);

    [processExpData.CriticCost,processExpData.CriticCostOptimizer] = update(...
        processExpData.CriticCostOptimizer,processExpData.CriticCost,criticCostGradient);

    % Update Lagrange multiplier
    processExpData.CurrLambda = max(0, ...
        processExpData.CurrLambda + processExpData.K * (mean(targetqCost) - processExpData.d));

    if processExpData.CurrLambda > 0
        disp("Lambda not null, constraints not satisfied: " + num2str(processExpData.CurrLambda));
    end
else
    processExpData.CurrLambda = 0;
end

% -------- Actor Update --------
actorGradient = dlfeval(processExpData.AccelActorGradFcn, ...
    processExpData.Critic, processExpData.Actor, ...
    miniBatch.Observation, processExpData);

[processExpData.Actor,processExpData.ActorOptimizer] = update(...
    processExpData.ActorOptimizer,processExpData.Actor,actorGradient);

actorParams = getLearnableParameters(processExpData.Actor);

% -------- Target Network Updates --------
processExpData.TargetCritic = syncParameters( ...
    processExpData.TargetCritic, processExpData.Critic, ...
    processExpData.TargetSmoothFactor);

if processExpData.UseCost
    processExpData.TargetCriticCost = syncParameters( ...
        processExpData.TargetCriticCost, processExpData.CriticCost, ...
        processExpData.TargetSmoothFactor);
end

processExpData.TargetActor = syncParameters( ...
    processExpData.TargetActor, processExpData.Actor, ...
    processExpData.TargetSmoothFactor);
end

function criticGradient = deepCriticGradient(critic,observation,action,targetq)
% Evaluate critic output
q = getValue(critic,observation,action,UseForward=true);

% Loss: MSE between q and targetq
criticLoss = mse(q, reshape(targetq,size(q)), DataFormat="CB");

% Gradient wrt critic learnables
criticGradient = dlgradient(criticLoss,critic.Learnables);
end

function actorGradient = deepActorGradient(critic,actor,observation,processExpData)
% Evaluate actions from current observations
action = getAction(actor,observation,UseForward=true);

% Compute critic Q-value
q = getValue(critic,observation,action);

if processExpData.UseCost
    qCost = getValue(processExpData.CriticCost,observation,action);
    qTot = (1/(1+processExpData.CurrLambda))*(q - processExpData.CurrLambda .* qCost);
else
    qTot = q;
end

% Loss: maximize Q (minimize -mean(Q))
actorLoss = -sum(qTot,"all")/numel(qTot);

% Gradient wrt actor learnables
actorGradient = dlgradient(actorLoss,actor.Learnables);
end