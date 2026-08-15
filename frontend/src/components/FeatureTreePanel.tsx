import { useDocStore } from '../store'

export default function FeatureTreePanel() {
  const order = useDocStore((s) => s.order)
  const nodes = useDocStore((s) => s.nodes)
  const rootId = useDocStore((s) => s.rootId)
  const selectedNodeId = useDocStore((s) => s.selectedNodeId)
  const selectNode = useDocStore((s) => s.selectNode)
  const setRootNode = useDocStore((s) => s.setRootNode)

  return (
    <div className="panel feature-tree">
      <h2>Feature Tree</h2>
      <ul>
        {order.map((id) => {
          const node = nodes[id]
          if (!node) return null
          const isRoot = id === rootId
          const isSelected = id === selectedNodeId
          return (
            <li key={id} className={isSelected ? 'selected' : ''}>
              <button className="node-row" onClick={() => selectNode(id)}>
                <span className="node-type">{node.type}</span>
                <span className="node-name">{node.name}</span>
              </button>
              <button
                className={`rollback-marker ${isRoot ? 'is-root' : ''}`}
                title={isRoot ? 'current output' : 'roll back to here'}
                onClick={() => setRootNode(id)}
              >
                {isRoot ? '●' : '○'}
              </button>
            </li>
          )
        })}
        {order.length === 0 && <li className="empty">no features yet</li>}
      </ul>
    </div>
  )
}
