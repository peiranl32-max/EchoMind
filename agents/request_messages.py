"""Shared initial prompt assembly for native and framework Agent execution."""
import json


def initial_messages(agent, req):
    def clean(text):
        return text.encode('utf-8', errors='ignore').decode('utf-8')
    messages = []
    if req.context:
        messages.append({'role': 'user', 'content': f'[背景信息]\n{clean(req.context)}'})
        messages.append({'role': 'assistant', 'content': '好的，我已了解背景信息。'})
    if req.entities:
        entities_text = json.dumps(req.entities, ensure_ascii=False)
        messages.append({'role': 'user', 'content': f'[结构化实体]\n{clean(entities_text)}'})
        messages.append({'role': 'assistant', 'content': '好的，我会结合这些结构化实体处理。'})
    role_packet = agent._build_role_packet(req)
    if role_packet:
        messages.append({'role': 'user', 'content': f'[角色输入契约]\n{clean(role_packet)}'})
        messages.append({'role': 'assistant', 'content': '好的，我会按照该角色的输入和输出契约处理。'})
    messages.append({'role': 'user', 'content': clean(req.message)})
    return messages
