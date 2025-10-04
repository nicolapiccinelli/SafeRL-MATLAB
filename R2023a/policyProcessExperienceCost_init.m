function blockparams = policyProcessExperienceCost_init(blk,blkid,oinfo,ainfo,experienceProcessor) %#ok<INUSL> 
% AGENT_STEP_INIT

% Revised: 6-1-2021
% Copyright 2021 The MathWorks, Inc.

import rl.codegen.sigconv.*

% mdl = bdroot(blk);

% get the signal interfaces
if isempty(oinfo)
    oiface = [];
else
    oiface = DynamicSLMeasurementInterface(oinfo);
end
if isempty(ainfo)
    aiface = [];
else
    aiface = DynamicSLMeasurementInterface(ainfo);
end
blockparams.ObservationInterface = oiface;
blockparams.ActionInterface      = aiface;
blockparams.ExperienceProcessor  = experienceProcessor;
blockparams.BlockID              = blkid;