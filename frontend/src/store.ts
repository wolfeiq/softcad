import { create } from 'zustand'
import { wsUrl } from './api'
import type { FeatureNodeData, ParamValue, ServerMessage } from './types'

interface MeshData {
  vertices: Float32Array
  faces: Uint32Array
  stiffness: Float32Array | null
}

type Status = 'disconnected' | 'connecting' | 'connected' | 'error'
export type ViewMode = 'solid' | 'stiffness'

interface DocState {
  projectId: string | null
  projectName: string
  nodes: Record<string, FeatureNodeData>
  order: string[]
  rootId: string | null
  selectedNodeId: string | null
  mesh: MeshData | null
  status: Status
  errorMessage: string | null
  viewMode: ViewMode

  connect: (projectId: string) => void
  disconnect: () => void
  setViewMode: (mode: ViewMode) => void
  selectNode: (id: string | null) => void
  setParam: (nodeId: string, key: string, value: ParamValue, commit: boolean) => void
  addNode: (nodeType: string, params: Record<string, ParamValue>, inputIds: string[], name?: string) => void
  setRootNode: (nodeId: string) => void
  undo: () => void
  redo: () => void
}

let socket: WebSocket | null = null

function send(msg: Record<string, unknown>) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(msg))
  }
}

export const useDocStore = create<DocState>((set, get) => ({
  projectId: null,
  projectName: '',
  nodes: {},
  order: [],
  rootId: null,
  selectedNodeId: null,
  mesh: null,
  status: 'disconnected',
  errorMessage: null,
  viewMode: 'solid',

  connect: (projectId: string) => {
    get().disconnect()
    set({ projectId, status: 'connecting', errorMessage: null, mesh: null })

    const ws = new WebSocket(wsUrl(projectId))
    socket = ws

    ws.onopen = () => set({ status: 'connected' })
    ws.onclose = () => set({ status: 'disconnected' })
    ws.onerror = () => set({ status: 'error' })

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data) as ServerMessage
      if (msg.type === 'document') {
        const nodes: Record<string, FeatureNodeData> = {}
        for (const n of msg.nodes) nodes[n.id] = n
        set((state) => ({
          projectName: msg.name,
          nodes,
          order: msg.order,
          rootId: msg.root,
          selectedNodeId: state.selectedNodeId && nodes[state.selectedNodeId] ? state.selectedNodeId : msg.root,
        }))
      } else if (msg.type === 'mesh') {
        set({
          mesh: {
            vertices: Float32Array.from(msg.vertices),
            faces: Uint32Array.from(msg.faces),
            stiffness: msg.stiffness?.length ? Float32Array.from(msg.stiffness) : null,
          },
        })
      } else if (msg.type === 'error') {
        set({ errorMessage: msg.message })
      }
    }
  },

  disconnect: () => {
    socket?.close()
    socket = null
  },

  setViewMode: (mode) => set({ viewMode: mode }),

  selectNode: (id) => set({ selectedNodeId: id }),

  setParam: (nodeId, key, value, commit) => {
    // optimistic local update so the param panel feels responsive even
    // before the recompiled mesh streams back
    set((state) => ({
      nodes: {
        ...state.nodes,
        [nodeId]: { ...state.nodes[nodeId], params: { ...state.nodes[nodeId].params, [key]: value } },
      },
    }))
    send({ type: 'set_param', node_id: nodeId, key, value, commit })
  },

  addNode: (nodeType, params, inputIds, name) => {
    send({ type: 'add_node', node_type: nodeType, params, input_ids: inputIds, name, set_root: true })
  },

  setRootNode: (nodeId) => {
    set({ rootId: nodeId })
    send({ type: 'set_root', node_id: nodeId })
  },

  undo: () => send({ type: 'undo' }),
  redo: () => send({ type: 'redo' }),
}))
