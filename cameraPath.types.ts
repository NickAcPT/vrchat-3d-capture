export interface CameraPathVector3 {
  X: number;
  Y: number;
  Z: number;
}

export interface CameraPathPoint {
  IsLocal: boolean;
  Position: CameraPathVector3;
  Rotation: CameraPathVector3;
  FocalDistance: number;
  Aperture: number;
  Hue: number;
  Saturation: number;
  Lightness: number;
  LookAtMeXOffset: number;
  LookAtMeYOffset: number;
  Zoom: number;
  Exposure: number;
  Speed: number;
  Duration: number;
  Index: number;
  PathIndex: number;
}

export type CameraPath = CameraPathPoint[];