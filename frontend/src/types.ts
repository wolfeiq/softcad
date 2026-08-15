export type ParamValue = number | string | boolean | number[] | string[] | Record<string, unknown>

export interface FeatureNodeData {
  id: string
  type: string
  name: string
  params: Record<string, ParamValue>
  inputs: string[]
}

export interface DocumentMessage {
  type: 'document'
  name: string
  root: string | null
  order: string[]
  nodes: FeatureNodeData[]
}

export interface MeshMessage {
  type: 'mesh'
  vertices: number[]
  faces: number[]
}

export interface ErrorMessage {
  type: 'error'
  message: string
}

export type ServerMessage = DocumentMessage | MeshMessage | ErrorMessage

export interface ProjectSummary {
  id: string
  name: string
}
