function Env = rlSimulinkEnvCost(mdl,blks,varargin)
% rlSimulinkEnv: Creates RL environment for Simulink models.
%
% ENV = rlSimulinkEnv(MDL,AGENTBLK) creates a Simulink environment interface 
% for Simulink model MDL that contains one or more RL Agent blocks. Specify 
% the block paths for the RL Agent blocks using AGENTBLK. Each RL Agent block 
% must reference an agent object in the MATLAB workspace.
%
% ENV = rlSimulinkEnv(MDL,AGENTBLK,OBSERVATIONINFO,ACTIONINFO) creates a 
% Simulink environment interface, defining the observation specifications 
% OBSERVATIONINFO and action specifications ACTIONINFO for each RL Agent block 
% in the Simulink model.
%
% ENV = rlSimulinkEnv(__,'UseFastRestart',TOGGLE) specifies whether to use 
% fast restart with the Simulink environment. To use fast restart, 
% set TOGGLE to true.
%
% For environments with a single RL Agent block, OBSERVATIONINFO and ACTIONINFO 
% must be arrays of <a href="matlab: help rlNumericSpec">rlNumericSpec</a> or <a href="matlab: help rlFiniteSetSpec">rlFiniteSetSpec</a> objects.
% 
% For environments with multiple RL Agent blocks, OBSERVATIONINFO and ACTIONINFO 
% must be cell arrays. Each element of the cell array must be an array of 
% <a href="matlab: help rlNumericSpec">rlNumericSpec</a> or <a href="matlab: help rlFiniteSetSpec">rlFiniteSetSpec</a> objects for the corresponding agent.
%
% You can also specify a reset function that will be executed before the
% start of each episode during training using the <a href="matlab: help rl.env.SimulinkEnvWithAgent/ResetFcn">ResetFcn</a> property.
%
% Example:
%
% 1) Create environment when the agent is available in MATLAB workspace:
%    mdl = 'rlSimplePendulumModel';
%    agentBlk = [mdl '/RL Agent'];
%
%    % create the environment
%    env = rlSimulinkEnv(mdl,agentBlk);
%
%    % include a reset function (randomly initialize theta0 in the model workspace)
%    env.ResetFcn = @(in) setVariable(in,'theta0',randn,'Workspace',mdl);
%
% 2) Create environment by specifying I/O specs:
%    mdl = 'rlSimplePendulumModel';
%    agentBlk = [mdl '/RL Agent'];
%    obsInfo = rlNumericSpec([3 1]);
%    obsInfo.Name = 'observations';
%    actInfo = rlNumericSpec([1 1]);
%    actInfo.Name = 'torque';
%
%    % create the environment
%    env = rlSimulinkEnv(mdl,agentBlk,obsInfo,actInfo);
%
%    % include a reset function (randomly initialize theta0 in the model workspace)
%    env.ResetFcn = @(in) setVariable(in,'theta0',randn,'Workspace',mdl);

% Copyright 2018-2020 The MathWorks Inc.

    narginchk(2,6);

    %% parse arguments
    p = inputParser;
    addRequired(p,'model'     ,@(x) validateattributes(x,{'char','string'},{'scalartext'}));
    addRequired(p,'agentBlock',@(x) validateattributes(x,{'char','string'},{}));
    addOptional(p,'observationInfo',{},@(x) validateattributes(x,{'rl.util.RLDataSpec','cell'},{},'','observationInfo'));
    addOptional(p,'actionInfo'     ,{},@(x) validateattributes(x,{'rl.util.RLDataSpec','cell'},{},'','actionInfo'     ));
    addParameter(p,'UseFastRestart','on');
    
    % parse
    parse(p,mdl,blks,varargin{:});
    
    % extract
    mdl             = p.Results.model;
    blks            = string(p.Results.agentBlock);
    observationInfo = p.Results.observationInfo;
    actionInfo      = p.Results.actionInfo;
    useFastRestart  = p.Results.UseFastRestart;
    
    if numel(blks) ~= numel(unique(blks))
        error(message('rl:env:SimulinkBlockEnvDuplicateBlockPath'));
    end

    % If I/O specs are not provided, extract from RL Agent blocks
    if isempty(observationInfo)
        [observationInfo,~] = rl.util.getIOSpecs(mdl,blks);
    end
    if isempty(actionInfo)
        [~,actionInfo] = rl.util.getIOSpecs(mdl,blks);
    end

    %% validate I/O specs
    numAgents = numel(string(blks));
    localValidateIOSpecs(numAgents,observationInfo,actionInfo);

    %% validate model
    % make sure the model is load-able
    allmdls = localLoadModel(mdl);

    % make sure the root model is consistent with the block path
    allagents = {};
    for i = 1:numel(allmdls)
        % make sure the referenced models are loaded
        % make sure the model is load-able
        % @todo update the usage of edit-time filter filterOutInactiveVariantSubsystemChoices(),
        % instead use the post-compile filter activeVariants().
        allagents = union(allagents,find_system(allmdls{i},...
            'MatchFilter', @Simulink.match.internal.filterOutInactiveVariantSubsystemChoices, ... % look only inside active choice of VSS
            'LookUnderMasks','on','FollowLinks','on','ReferenceBlock','rllib_extension_24b/RL Agent with Cost'));
    end

    %% validate RL Agent blocks
    agentNames = "";
    for i = 1:numAgents
        % make sure the agent block is our rl library block
        if ~strcmpi(get_param(blks(i),'MaskType'),'RL Agent')
            error(message('rl:env:SimulinkBlockEnvInvalidAgentBlock'));
        end
        % make sure the agent block is a member of the root model
        if ~ismember(blks(i),allagents)
            error(message('rl:env:SimulinkBlockEnvAgentBlockNotMemberOfModel',blks,mdl));
        end
        agentNames(i) = string(get_param(blks(i),'Agent'));
    end

    % make sure there are no duplicate agent blocks
    if numel(agentNames) ~= numel(unique(agentNames))
        error(message('rl:env:SimulinkBlockEnvDuplicateAgentBlocks'));
    end

    %% create environment
    % catch any errors thrown by the construction of the Simulink environment
    % and package them as if they were thrown here
    try
        Env = rl.env.SimulinkEnvWithAgent(mdl,blks,observationInfo,actionInfo,useFastRestart);
    catch ex
        throwAsCaller(ex);
    end
end
function allMdls = localLoadModel(mdl)
    % load the model and throw any errors
    try
        load_system(mdl);
        % @todo update the usage of edit-time filter filterOutCodeInactiveVariantSubsystemChoices()
        % instead use the post-compile filter codeCompileVariants() - g2604300
        allMdls = find_mdlrefs(mdl ,'MatchFilter',@Simulink.match.internal.filterOutCodeInactiveVariantSubsystemChoices); % look only inside code active choice of VSS
    catch ex
        me = MException(message('rl:env:SimulinkBlockEnvCouldNotLoadModel',mdl));
        me = addCause(me,ex);
        throw(me);
    end
    % load referenced models
    for ct = 1:numel(allMdls)
        rmdl = allMdls{ct};
        if ~strcmp(mdl,rmdl)
            try
                load_system(rmdl);
            catch ex
                me = MException(message('rl:env:SimulinkBlockEnvCouldNotLoadRefModel',allMdls{ct}));
                me = addCause(me,ex);
                throw(me);
            end
        end
    end
end
function localValidateIOSpecs(numAgents,oinfo,ainfo)
    if numAgents == 1
        % oinfo and ainfo must be RLDataSpec arrays
        validObsInfoType    = isa(oinfo,'rl.util.RLDataSpec');
        validActInfoType    = isa(ainfo,'rl.util.RLDataSpec');
        validObsInfoNumElements = true;
        validActInfoNumElements = true;
    else
        % oinfo and ainfo must be cell arrays
        isRLDataSpec = @(x) all(cellfun(@(y)isa(y,'rl.util.RLDataSpec'),x));
        validObsInfoType   = iscell(oinfo) && isRLDataSpec(oinfo);
        validActInfoType   = iscell(ainfo) && isRLDataSpec(ainfo);
        validObsInfoNumElements = numel(oinfo)==numAgents;
        validActInfoNumElements = numel(ainfo)==numAgents;
    end
    if ~(validObsInfoType && validObsInfoNumElements)
        error(message('rl:env:SimulinkBlockEnvInvalidObservationInfo'));
    end
    if ~(validActInfoType && validActInfoNumElements)
        error(message('rl:env:SimulinkBlockEnvInvalidActionInfo'));
    end
end