import type { CameraPath, CameraPathPoint } from "./cameraPath.types";

export type PlayerLookType = false | true | "highOnly";

export interface PathGeneratorConfig {
    heightLevelCount: number;
    centerDistance: number;
    pointsPerLevel: number;
    totalPathTimeSeconds: number;
    anchorPointCount: number;
    playerLookTargetY: number;
    cameraAtPlayerLookTargetY: boolean;
    levelSpacing: number;
    doPlayerLook: PlayerLookType;
    aimOutwards?: boolean;
}

export const DEFAULT_CONFIG: PathGeneratorConfig = {
    heightLevelCount: 3,
    centerDistance: 2.0,
    pointsPerLevel: 6,
    totalPathTimeSeconds: 3,
    anchorPointCount: 0,
    playerLookTargetY: 1.6,
    cameraAtPlayerLookTargetY: false,
    levelSpacing: 0.25,
    doPlayerLook: false,
    aimOutwards: false,
};

function normalizeAngle(degrees: number): number {
    const wrapped = degrees % 360;
    return wrapped < 0 ? wrapped + 360 : wrapped;
}

function toEulerLookingAt(
    fromX: number,
    fromY: number,
    fromZ: number,
    targetX: number,
    targetY: number,
    targetZ: number,
    aimOutwards = false
) {
    const dx = targetX - fromX;
    const dy = targetY - fromY;
    const dz = targetZ - fromZ;

    const horizontalDistance = Math.hypot(dx, dz);
    const yaw = normalizeAngle((Math.atan2(dx, dz) * 180) / Math.PI);
    const pitch = (-Math.atan2(dy, horizontalDistance) * 180) / Math.PI;

    return {
        X: pitch,
        Y: normalizeAngle(yaw + (aimOutwards ? 180 : 0)),
        Z: 0,
    };
}

export function generateCameraPath(config: Partial<PathGeneratorConfig> = {}): CameraPath {
    const cfg = { ...DEFAULT_CONFIG, ...config };
    const output: CameraPath = [];

    const PATH_POINT_DEFAULTS: Partial<CameraPathPoint> = {
        FocalDistance: 2.0,
        Aperture: 15.0,
        Hue: 120.0,
        Saturation: 100.0,
        Lightness: 50.0,
        LookAtMeXOffset: 0.0,
        LookAtMeYOffset: 0.0,
        Zoom: 45.0000038,
        Exposure: 0.0,
        Speed: 15.0,
        PathIndex: 0,
        IsLocal: true,
    };

    const TOTAL_POINT_COUNT = cfg.heightLevelCount * cfg.pointsPerLevel + 1;
    const EFFECTIVE_TIME_SEGMENT_COUNT = Math.max(
        TOTAL_POINT_COUNT - 1 - cfg.anchorPointCount,
        1
    );
    const POINT_DURATION_SECONDS = cfg.totalPathTimeSeconds / EFFECTIVE_TIME_SEGMENT_COUNT;

    const globalLevelOffset = 0.25; //(cfg.heightLevelCount - 1) / 2;
    for (let level = 0; level < cfg.heightLevelCount; level++) {
        const levelY =
            level * cfg.levelSpacing +
            globalLevelOffset +
            (cfg.cameraAtPlayerLookTargetY ? -cfg.playerLookTargetY : 0);
        const isLastLevel = level === cfg.heightLevelCount - 1;
        const pointsInThisLevel = isLastLevel ? cfg.pointsPerLevel + 1 : cfg.pointsPerLevel;
        let pointIndex = 0;

        for (let point = 0; point < pointsInThisLevel; point++) {
            const index = level * cfg.pointsPerLevel + pointIndex;
            const angle = (point / cfg.pointsPerLevel) * Math.PI * 2;
            pointIndex++;

            const x = Math.cos(angle) * cfg.centerDistance;
            const z = Math.sin(angle) * cfg.centerDistance;
            const isLastPoint = index === TOTAL_POINT_COUNT - 1;
            const duration = isLastPoint ? 0 : POINT_DURATION_SECONDS;
            let targetY = levelY;
            // If PlayerLookType is "highOnly", only do the look target for when the camera is above the y level of the player
            if ((cfg.doPlayerLook === "highOnly" && levelY >= cfg.playerLookTargetY) || cfg.doPlayerLook === true) {
                targetY = cfg.playerLookTargetY;
            }

            output.push({
                ...(PATH_POINT_DEFAULTS as Omit<
                    CameraPathPoint,
                    "Position" | "Rotation" | "Index"
                >),
                Speed: PATH_POINT_DEFAULTS.Speed ?? 0.2,
                Duration: duration,
                Position: {
                    X: x,
                    Y: levelY,
                    Z: z,
                },
                Rotation: toEulerLookingAt(x, levelY, z, 0, targetY, 0, cfg.aimOutwards),
                Index: index,
            });
        }
    }
    // print lowest height
    const lowest = output.reduce((lowest, point) => {
        return point.Position.Y < lowest ? point.Position.Y : lowest;
    }, Infinity);
    console.log("Lowest point Y:", lowest);
    return output;
}
