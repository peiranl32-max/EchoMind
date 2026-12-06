"""SDK fixture envelope; does not rewrite frozen evaluation input/expectations."""
import json

def protocol_text(text):
    return json.dumps({'format':'echomind.reply.v1','summary':text,
                      'policy_refs':[],'action_refs':[],'case_refs':[],'date_refs':[]},ensure_ascii=False)
