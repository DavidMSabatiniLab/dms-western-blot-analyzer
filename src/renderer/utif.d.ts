declare module 'utif' {
  interface IFD {
    width: number
    height: number
    data: Uint8Array
    t258?: number[]  // BitsPerSample
    t277?: number[]  // SamplesPerPixel
    t262?: number[]  // PhotometricInterpretation
    [key: string]: unknown
  }
  function decode(buffer: ArrayBuffer): IFD[]
  function decodeImage(buffer: ArrayBuffer, ifd: IFD, ifds?: IFD[]): void
  function toRGBA8(ifd: IFD): Uint8Array
}
