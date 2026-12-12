"""Application-only Compose management. Never writes credentials or renders config values."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENT = ROOT / 'deployment'
COMPOSE_FILE = DEPLOYMENT / 'docker-compose.yml'
SETTINGS = DEPLOYMENT / 'local.settings.json'
PROJECT = 'echomind-mcp'
APP = 'echomind-app'
BACKUP = 'echomind-app-pre-compose-20261117'
MOUNTS = {'/app/data/chroma':'ECHOMIND_HOST_CHROMA_PATH',
          '/app/data/eval':'ECHOMIND_HOST_EVAL_PATH',
          '/app/logs':'ECHOMIND_HOST_LOGS_PATH', '/app/skills':'ECHOMIND_HOST_SKILLS_PATH'}


def run(args, env=None, required=True):
    result = subprocess.run(['docker', *args], env=env, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    if required and result.returncode:
        # Docker/Compose error output may contain resolved configuration. Never echo it.
        raise RuntimeError('Docker operation failed: ' + args[0])
    return result


def inspect(name=APP):
    result = run(['container', 'inspect', name], required=False)
    return json.loads(result.stdout)[0] if result.returncode == 0 else None


def settings_from_container(container):
    networks = list(container['NetworkSettings']['Networks'])
    if len(networks) != 1:
        raise RuntimeError('Expected one existing application network')
    paths = {MOUNTS[m['Destination']]: m['Source'] for m in container['Mounts']
             if m['Destination'] in MOUNTS and m['Type'] == 'bind'}
    if set(paths) != set(MOUNTS.values()):
        raise RuntimeError('Existing application bind mounts are incomplete')
    ports = container['HostConfig']['PortBindings'].get('8000/tcp') or []
    if len(ports) != 1 or ports[0].get('HostIp') not in ('', '0.0.0.0', None):
        raise RuntimeError('Review nonstandard application port bindings before deployment')
    return {'schema_version':1, 'image':container['Config']['Image'],
            'network':networks[0], 'http_port':ports[0]['HostPort'], 'paths':paths}


def environment(container, settings, process_env=None):
    env = dict(os.environ if process_env is None else process_env)
    if container:
        # Reuse exact current values in memory; nothing secret is placed in argv/files.
        env.update(item.split('=',1) for item in container['Config'].get('Env', []) if '=' in item)
    if not env.get('ANTHROPIC_API_KEY') or not env.get('REDIS_URL'):
        raise RuntimeError('Existing runtime credentials unavailable; set process variables locally')
    env.update(settings['paths'])
    env.update(ECHOMIND_IMAGE=settings['image'], ECHOMIND_NETWORK=settings['network'],
               ECHOMIND_HTTP_PORT=str(settings['http_port']))
    if 'routing_log_dir' in settings:
        value = settings['routing_log_dir']
        if not isinstance(value,str) or (value and (not value.startswith('/app/logs/') or '..' in PurePosixPath(value).parts)):
            raise RuntimeError('routing_log_dir must be empty or beneath /app/logs/')
        env['ECHOMIND_ROUTING_LOG_DIR'] = value
    # Prevent an ambient alternative Compose file/project/profile from changing the target.
    for key in ('COMPOSE_FILE','COMPOSE_PROJECT_NAME','COMPOSE_PROFILES','COMPOSE_ENV_FILES'):
        env.pop(key, None)
    return env


def compose_args(*args):
    return ['compose', '--project-name', PROJECT, '--project-directory', str(DEPLOYMENT),
            '--env-file', str(DEPLOYMENT / 'compose.defaults'),
            '--file', str(COMPOSE_FILE), *args]


def load_settings(container):
    if SETTINGS.exists():
        settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
        if settings.get('schema_version') != 1 or set(settings.get('paths', {})) != set(MOUNTS.values()):
            raise RuntimeError('Invalid local deployment settings')
        return settings
    if container is None:
        raise RuntimeError('No current application or saved deployment settings')
    settings = settings_from_container(container)
    SETTINGS.write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
    return settings


def restore_backup():
    backup = inspect(BACKUP)
    if not backup:
        raise RuntimeError('No pre-Compose application backup is available')
    if inspect():
        run(['stop','--time','20',APP]); run(['rm',APP])  # no -v, never remove volumes
    run(['rename',BACKUP,APP]); run(['start',APP])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','up','status','rollback'])
    action = parser.parse_args(argv).action
    if action == 'rollback':
        restore_backup(); print('Restored pre-Compose application; infrastructure unchanged.'); return
    container = inspect()
    if action == 'status':
        labels = (container or {}).get('Config',{}).get('Labels') or {}
        state = (container or {}).get('State',{})
        print(json.dumps({'container':APP,'running':state.get('Running',False),
                          'health':state.get('Health',{}).get('Status'),
                          'compose_project':labels.get('com.docker.compose.project'),
                          'compose_service':labels.get('com.docker.compose.service'),
                          'image':(container or {}).get('Config',{}).get('Image')},ensure_ascii=False))
        return
    settings = load_settings(container)
    env = environment(container,settings)
    run(['network','inspect',settings['network']])
    run(['image','inspect',settings['image']])
    run(compose_args('config','--quiet'),env=env)
    if action == 'plan':
        print(json.dumps({'project':PROJECT,'service':'echomind','image':settings['image'],
                          'network':settings['network'],'http_port':settings['http_port'],
                          'data_mounts_preserved':True,'skills_read_only':True,
                          'secrets_written':False,'infrastructure_recreated':False},ensure_ascii=False))
        return
    labels = (container or {}).get('Config',{}).get('Labels') or {}
    adopted = bool(container and labels.get('com.docker.compose.project') != PROJECT)
    if adopted and inspect(BACKUP):
        raise RuntimeError('Pre-Compose backup already exists; inspect state before adoption')
    if adopted:
        run(['stop','--time','20',APP]); run(['rename',APP,BACKUP])
    try:
        run(compose_args('up','--detach','--no-deps','--no-build','--pull','never',
                         '--wait','--wait-timeout','90','echomind'),env=env)
        current = inspect()
        if not current or current['State'].get('Health',{}).get('Status') != 'healthy':
            raise RuntimeError('Compose application did not become healthy')
    except Exception:
        if adopted:
            restore_backup()
        raise RuntimeError('Compose activation failed; raw configuration/logs suppressed') from None
    print('Compose-managed application is healthy; database containers and volumes unchanged.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Only local safe messages are printed, never subprocess stdout/stderr.
        print(str(exc),file=sys.stderr)
        sys.exit(1)
