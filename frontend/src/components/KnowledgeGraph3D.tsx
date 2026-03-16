/**
 * 3D Knowledge Graph Component
 * 
 * Interactive 3D visualization of regulation knowledge base
 * using Three.js for rendering force-directed graph
 */

import React, { useRef, useEffect, useState, useCallback } from 'react';
import { Card, Space, Typography, Tag, Spin } from 'antd';
import * as THREE from 'three';
import type { KnowledgeNode, KnowledgeEdge } from '../types/api';

const { Text } = Typography;

interface KnowledgeGraph3DProps {
  nodes: KnowledgeNode[];
  edges: KnowledgeEdge[];
  highlightedNodes?: string[];
  onNodeClick?: (node: KnowledgeNode) => void;
  width?: number;
  height?: number;
}

const KnowledgeGraph3D: React.FC<KnowledgeGraph3DProps> = ({
  nodes,
  edges,
  highlightedNodes = [],
  onNodeClick,
  width = 800,
  height = 600,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const nodeMeshesRef = useRef<Map<string, THREE.Mesh>>(new Map());
  const [isLoading, setIsLoading] = useState(true);
  const [selectedNode, setSelectedNode] = useState<KnowledgeNode | null>(null);
  const [hoveredNode, setHoveredNode] = useState<string | null>(null);

  // Category colors
  const categoryColors: Record<string, number> = {
    'JGJ 80-2016': 0x1E3A8A,      // Blue
    'JGJ 59-2011': 0x16A34A,      // Green
    'GB 50870': 0xEA580C,         // Orange
    'default': 0x6B7280,          // Gray
  };

  const getNodeColor = (category: string) => {
    return categoryColors[category] || categoryColors.default;
  };

  // Initialize Three.js scene
  useEffect(() => {
    if (!containerRef.current) return;

    // Scene setup
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xF8FAFC);
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(75, width / height, 0.1, 1000);
    camera.position.z = 50;
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    containerRef.current.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambientLight);

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.4);
    directionalLight.position.set(10, 10, 10);
    scene.add(directionalLight);

    // Controls (simple mouse rotation)
    let isDragging = false;
    let previousMousePosition = { x: 0, y: 0 };

    const handleMouseDown = (e: MouseEvent) => {
      isDragging = true;
      previousMousePosition = { x: e.clientX, y: e.clientY };
    };

    const handleMouseMove = (e: MouseEvent) => {
      if (!isDragging) {
        // Raycasting for hover
        const mouse = new THREE.Vector2(
          (e.offsetX / width) * 2 - 1,
          -(e.offsetY / height) * 2 + 1
        );
        
        const raycaster = new THREE.Raycaster();
        raycaster.setFromCamera(mouse, camera);
        
        const nodeMeshes = Array.from(nodeMeshesRef.current.values());
        const intersects = raycaster.intersectObjects(nodeMeshes);
        
        if (intersects.length > 0) {
          const mesh = intersects[0].object as THREE.Mesh;
          const nodeId = mesh.userData.id;
          setHoveredNode(nodeId);
          containerRef.current!.style.cursor = 'pointer';
        } else {
          setHoveredNode(null);
          containerRef.current!.style.cursor = 'default';
        }
        return;
      }

      const deltaX = e.clientX - previousMousePosition.x;
      const deltaY = e.clientY - previousMousePosition.y;

      // Rotate scene
      scene.rotation.y += deltaX * 0.01;
      scene.rotation.x += deltaY * 0.01;

      previousMousePosition = { x: e.clientX, y: e.clientY };
    };

    const handleMouseUp = () => {
      isDragging = false;
    };

    const handleClick = (e: MouseEvent) => {
      if (isDragging) return;

      const mouse = new THREE.Vector2(
        (e.offsetX / width) * 2 - 1,
        -(e.offsetY / height) * 2 + 1
      );

      const raycaster = new THREE.Raycaster();
      raycaster.setFromCamera(mouse, camera);

      const nodeMeshes = Array.from(nodeMeshesRef.current.values());
      const intersects = raycaster.intersectObjects(nodeMeshes);

      if (intersects.length > 0) {
        const mesh = intersects[0].object as THREE.Mesh;
        const node = mesh.userData as KnowledgeNode;
        setSelectedNode(node);
        onNodeClick?.(node);
      }
    };

    const canvas = renderer.domElement;
    canvas.addEventListener('mousedown', handleMouseDown);
    canvas.addEventListener('mousemove', handleMouseMove);
    canvas.addEventListener('mouseup', handleMouseUp);
    canvas.addEventListener('click', handleClick);

    // Animation loop
    let animationId: number;
    const animate = () => {
      animationId = requestAnimationFrame(animate);
      renderer.render(scene, camera);
    };
    animate();

    setIsLoading(false);

    return () => {
      cancelAnimationFrame(animationId);
      canvas.removeEventListener('mousedown', handleMouseDown);
      canvas.removeEventListener('mousemove', handleMouseMove);
      canvas.removeEventListener('mouseup', handleMouseUp);
      canvas.removeEventListener('click', handleClick);
      renderer.dispose();
      if (containerRef.current?.contains(renderer.domElement)) {
        containerRef.current.removeChild(renderer.domElement);
      }
    };
  }, [width, height, onNodeClick]);

  // Create/update nodes and edges
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || nodes.length === 0) return;

    // Clear existing
    nodeMeshesRef.current.forEach((mesh) => {
      scene.remove(mesh);
    });
    nodeMeshesRef.current.clear();

    // Create nodes
    nodes.forEach((node) => {
      const geometry = new THREE.SphereGeometry(1, 32, 32);
      const material = new THREE.MeshPhongMaterial({
        color: getNodeColor(node.category),
        transparent: true,
        opacity: 0.8,
      });

      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(node.x, node.y, node.z);
      mesh.userData = node;

      // Highlight if selected
      if (highlightedNodes.includes(node.id)) {
        mesh.scale.set(1.5, 1.5, 1.5);
        material.emissive = new THREE.Color(0xff0000);
        material.emissiveIntensity = 0.3;
      }

      scene.add(mesh);
      nodeMeshesRef.current.set(node.id, mesh);
    });

    // Create edges
    edges.forEach((edge) => {
      const sourceNode = nodes.find((n) => n.id === edge.source);
      const targetNode = nodes.find((n) => n.id === edge.target);

      if (sourceNode && targetNode) {
        const points = [
          new THREE.Vector3(sourceNode.x, sourceNode.y, sourceNode.z),
          new THREE.Vector3(targetNode.x, targetNode.y, targetNode.z),
        ];

        const geometry = new THREE.BufferGeometry().setFromPoints(points);
        const material = new THREE.LineBasicMaterial({
          color: 0x9CA3AF,
          transparent: true,
          opacity: 0.3,
        });

        const line = new THREE.Line(geometry, material);
        scene.add(line);
      }
    });
  }, [nodes, edges, highlightedNodes]);

  // Zoom controls
  const handleZoom = useCallback((delta: number) => {
    const camera = cameraRef.current;
    if (!camera) return;
    
    camera.position.z = Math.max(10, Math.min(100, camera.position.z + delta));
  }, []);

  return (
    <div style={{ position: 'relative' }}>
      <div
        ref={containerRef}
        style={{
          width,
          height,
          border: '1px solid #E5E7EB',
          borderRadius: '8px',
          overflow: 'hidden',
        }}
      />

      {isLoading && (
        <div
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            background: 'rgba(255,255,255,0.8)',
          }}
        >
          <Spin tip="加载3D视图..." />
        </div>
      )}

      {/* Controls */}
      <div
        style={{
          position: 'absolute',
          bottom: 16,
          right: 16,
          display: 'flex',
          gap: '8px',
        }}
      >
        <button
          onClick={() => handleZoom(-5)}
          style={{
            width: 32,
            height: 32,
            borderRadius: '50%',
            border: 'none',
            background: '#1E3A8A',
            color: '#FFF',
            cursor: 'pointer',
          }}
        >
          +
        </button>
        <button
          onClick={() => handleZoom(5)}
          style={{
            width: 32,
            height: 32,
            borderRadius: '50%',
            border: 'none',
            background: '#1E3A8A',
            color: '#FFF',
            cursor: 'pointer',
          }}
        >
          -
        </button>
      </div>

      {/* Info panel */}
      {selectedNode && (
        <Card
          size="small"
          style={{
            position: 'absolute',
            top: 16,
            left: 16,
            width: 280,
            background: 'rgba(255,255,255,0.95)',
          }}
          title={selectedNode.label}
        >
          <Space direction="vertical">
            <Tag color="blue">{selectedNode.category}</Tag>
            <Text type="secondary">ID: {selectedNode.id}</Text>
            {hoveredNode === selectedNode.id && (
              <Text type="secondary">点击查看详情</Text>
            )}
          </Space>
        </Card>
      )}

      {/* Legend */}
      <Card
        size="small"
        style={{
          position: 'absolute',
          top: 16,
          right: 16,
          background: 'rgba(255,255,255,0.95)',
        }}
      >
        <Space direction="vertical" size="small">
          <Text strong>规范类型</Text>
          {Object.entries(categoryColors).map(([category, color]) => (
            category !== 'default' && (
              <Space key={category}>
                <span
                  style={{
                    width: 12,
                    height: 12,
                    borderRadius: '50%',
                    background: `#${color.toString(16).padStart(6, '0')}`,
                  }}
                />
                <Text style={{ fontSize: 12 }}>{category}</Text>
              </Space>
            )
          ))}
        </Space>
      </Card>
    </div>
  );
};

export default KnowledgeGraph3D;
