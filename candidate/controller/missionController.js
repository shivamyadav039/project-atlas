/**
 * PROJECT ATLAS — Candidate Mission Controller (Level 1 — Time-Optimal)
 *
 * Pure, deterministic mission controller for ATLAS-6R pick-and-place
 * with time-optimal obstacle-hugging 3D planning, direct-segment
 * shortcutting, sensor uncertainty tolerance, and slip recovery.
 */

import { planJointPath, getCollisionFreeIK } from '../strategies/motionPlanner.js';

function moveAlongPath(tools, waypoints, speedScale = 1.0) {
  for (const joints of waypoints) {
    const res = tools.moveJoints(joints, { speedScale });
    if (!res.ok) {
      throw new Error(`moveJoints failed [${res.code}]: ${res.message}`);
    }
  }
}

function tryDirectMove(tools, targetPose, safetyMargin = 0.0) {
  const startJoints = tools.getJointPositions().data;
  const sols = getCollisionFreeIK(tools, targetPose, startJoints, safetyMargin);
  for (const goalQ of sols) {
    const seg = tools.checkCollision({ fromJoints: startJoints, toJoints: goalQ }, { safetyMargin });
    if (seg.ok && !seg.data.colliding) {
      return goalQ;
    }
  }
  return null;
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const destination = env.destination;
  const targetId = destination.targetObjectId || env.objects[0]?.id || 'EM-01';

  let objPose = tools.getObjectPose(targetId).data;
  const objSizeZ = objPose.size?.[2] ?? 0.08;
  const hoverOffset = 0.06;

  const graspPose = {
    position: [objPose.position[0], objPose.position[1], objPose.position[2]],
    yaw: objPose.yaw ?? 0,
  };
  const preGraspPose = {
    position: [objPose.position[0], objPose.position[1], objPose.position[2] + hoverOffset],
    yaw: objPose.yaw ?? 0,
  };

  if (tools.inspectGripper().data.state !== 'open') {
    tools.openGripper();
  }

  // 1. Approach graspPose: direct if swept-clear, or <=2-hop plan, otherwise via preGraspPose
  const directGraspQ = tryDirectMove(tools, graspPose, 0.0);
  if (directGraspQ) {
    tools.setPlannedPath([tools.getEndEffectorPose().data.position, graspPose.position]);
    const res = tools.moveJoints(directGraspQ, { speedScale: 1.0 });
    if (!res.ok) throw new Error(`moveJoints failed [${res.code}]: ${res.message}`);
  } else {
    const startJoints = tools.getJointPositions().data;
    const directPlan = planJointPath(tools, startJoints, graspPose, env, 0.0);
    if (directPlan.ok && directPlan.waypoints.length <= 2) {
      tools.setPlannedPath([tools.getEndEffectorPose().data.position, ...directPlan.viaPositions]);
      moveAlongPath(tools, directPlan.waypoints, 1.0);
    } else {
      const toPreGrasp = planJointPath(tools, startJoints, preGraspPose, env);
      if (!toPreGrasp.ok) {
        throw new Error(`Pre-grasp plan failed: ${toPreGrasp.reason}`);
      }
      tools.setPlannedPath([
        tools.getEndEffectorPose().data.position,
        ...toPreGrasp.viaPositions,
        graspPose.position,
      ]);
      moveAlongPath(tools, toPreGrasp.waypoints, 1.0);

      const descendQ = tryDirectMove(tools, graspPose, 0.0);
      if (descendQ) {
        const res = tools.moveJoints(descendQ, { speedScale: 1.0 });
        if (!res.ok) throw new Error(`moveJoints failed [${res.code}]: ${res.message}`);
      } else {
        const fallback = planJointPath(tools, tools.getJointPositions().data, graspPose, env, 0.0);
        if (!fallback.ok) throw new Error(`Grasp descent failed: ${fallback.reason}`);
        moveAlongPath(tools, fallback.waypoints, 1.0);
      }
    }
  }

  // 2. Close gripper with fault & slip recovery
  let grasped = false;
  const maxGraspAttempts = 5;
  for (let attempt = 1; attempt <= maxGraspAttempts; attempt += 1) {
    const gripRes = tools.closeGripper();
    const gripState = tools.inspectGripper().data;

    if (gripRes.ok && gripState.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    // Recover from GRIPPER_SLIP_FAULT (retry in-place first) or OBJECT_NOT_IN_RANGE (re-align)
    tools.openGripper();
    if (gripRes.code !== 'GRIPPER_SLIP_FAULT' || attempt >= 2) {
      objPose = tools.getObjectPose(targetId).data;
      const retryGraspPose = {
        position: [objPose.position[0], objPose.position[1], objPose.position[2]],
        yaw: objPose.yaw ?? 0,
      };
      const retryQ = tryDirectMove(tools, retryGraspPose, 0.0);
      if (retryQ) {
        tools.moveJoints(retryQ, { speedScale: 1.0 });
      } else {
        const retryPlan = planJointPath(tools, tools.getJointPositions().data, retryGraspPose, env, 0.0);
        if (!retryPlan.ok) throw new Error(`Retry grasp plan failed: ${retryPlan.reason}`);
        moveAlongPath(tools, retryPlan.waypoints, 1.0);
      }
    }
  }

  if (!grasped) {
    throw new Error(`Failed to grasp ${targetId} after ${maxGraspAttempts} attempts`);
  }

  // 3. Plan transit to placePose: try direct/obstacle-hugging to placePose, or via prePlacePose
  const destYaw = destination.yaw ?? 0;
  const placeZ = (destination.surfaceZ ?? (destination.position[2] - objSizeZ * 0.5)) + objSizeZ * 0.5 + 0.003;
  const placePose = {
    position: [destination.position[0], destination.position[1], placeZ],
    yaw: destYaw,
  };
  const prePlacePose = {
    position: [destination.position[0], destination.position[1], placeZ + hoverOffset],
    yaw: destYaw,
  };

  // Lift slightly if needed, or transit directly if <= 2 hops
  const currentJoints = tools.getJointPositions().data;
  const directPlacePlan = planJointPath(tools, currentJoints, placePose, env, 0.001);

  if (directPlacePlan.ok && directPlacePlan.waypoints.length <= 2) {
    tools.setPlannedPath([tools.getEndEffectorPose().data.position, ...directPlacePlan.viaPositions]);
    moveAlongPath(tools, directPlacePlan.waypoints, 1.0);
  } else {
    // Lift to post-grasp hover, transit to pre-place, then descend
    const postGraspPose = {
      position: [objPose.position[0], objPose.position[1], objPose.position[2] + 0.10],
      yaw: objPose.yaw ?? 0,
    };
    const liftQ = tryDirectMove(tools, postGraspPose, 0.001);
    if (liftQ) {
      tools.moveJoints(liftQ, { speedScale: 1.0 });
    }

    const toPrePlace = planJointPath(tools, tools.getJointPositions().data, prePlacePose, env);
    if (!toPrePlace.ok) {
      throw new Error(`Pre-place plan failed: ${toPrePlace.reason}`);
    }
    tools.setPlannedPath([
      tools.getEndEffectorPose().data.position,
      ...toPrePlace.viaPositions,
      placePose.position,
    ]);
    moveAlongPath(tools, toPrePlace.waypoints, 1.0);

    const placeQ = tryDirectMove(tools, placePose, 0.0);
    if (placeQ) {
      tools.moveJoints(placeQ, { speedScale: 1.0 });
    } else {
      const descPlan = planJointPath(tools, tools.getJointPositions().data, placePose, env, 0.0);
      if (!descPlan.ok) throw new Error(`Place descent failed: ${descPlan.reason}`);
      moveAlongPath(tools, descPlan.waypoints, 1.0);
    }
  }

  // 4. Safe release
  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    throw new Error(`openGripper failed [${releaseRes.code}]: ${releaseRes.message}`);
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-time-optimal-v2',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus,
  };
}

export default runMission;
