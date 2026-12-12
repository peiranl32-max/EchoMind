"""Offline deployment tests. No Docker, model, network or storage operations."""
import copy
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('deployment_manage',Path(__file__).with_name('manage.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def container():
    return {'Config':{'Image':'echomind-mcp:installed-20261117','Labels':{},
                      'Env':['ANTHROPIC_API_KEY=synthetic-secret','REDIS_URL=redis://synthetic',
                             'ANTHROPIC_MODEL=unchanged-model']},
            'NetworkSettings':{'Networks':{'existing-network':{}}},
            'HostConfig':{'PortBindings':{'8000/tcp':[{'HostIp':'','HostPort':'8000'}]}},
            'Mounts':[{'Destination':dest,'Type':'bind','Source':'C:/existing/'+str(i)}
                      for i,dest in enumerate(m.MOUNTS)],
            'State':{'Running':True,'Health':{'Status':'healthy'}}}


class DeploymentTests(unittest.TestCase):
    def test_settings_preserve_all_mounts_without_secrets(self):
        settings=m.settings_from_container(container())
        self.assertEqual(len(settings['paths']),4)
        self.assertNotIn('synthetic-secret',json.dumps(settings))
        self.assertNotIn('REDIS_URL',json.dumps(settings))

    def test_credentials_are_only_in_subprocess_environment(self):
        c=container();settings=m.settings_from_container(c)
        env=m.environment(c,settings,{'COMPOSE_FILE':'unwanted','ANTHROPIC_API_KEY':'ambient-other'})
        self.assertEqual(env['ANTHROPIC_API_KEY'],'synthetic-secret')
        self.assertEqual(env['ANTHROPIC_MODEL'],'unchanged-model')
        self.assertNotIn('COMPOSE_FILE',env)
        self.assertNotIn('synthetic-secret',' '.join(m.compose_args('config','--quiet')))

    def test_explicit_env_file_prevents_implicit_dotenv_loading(self):
        args=m.compose_args('config','--quiet')
        self.assertIn('--env-file',args)
        self.assertTrue(args[args.index('--env-file')+1].endswith('compose.defaults'))
        self.assertIn('--quiet',args)
        self.assertEqual(Path(args[args.index('--file')+1]),m.COMPOSE_FILE)
        self.assertEqual(Path(args[args.index('--project-directory')+1]),m.COMPOSE_FILE.parent)

    def test_missing_credential_fails(self):
        with self.assertRaises(RuntimeError):m.environment(None,m.settings_from_container(container()),{})

    def test_optional_observation_setting_does_not_change_credentials(self):
        c=container();settings=m.settings_from_container(c)
        settings['routing_log_dir']='/app/logs/routing-policy/run-one'
        env=m.environment(c,settings,{})
        self.assertEqual(env['ECHOMIND_ROUTING_LOG_DIR'],settings['routing_log_dir'])
        self.assertEqual(env['ANTHROPIC_API_KEY'],'synthetic-secret')
        for path in ('/app/data/eval','/app/logs/../data'):
            settings['routing_log_dir']=path
            with self.assertRaises(RuntimeError):m.environment(c,settings,{})

    def test_missing_mount_fails(self):
        c=container();c['Mounts'].pop()
        with self.assertRaises(RuntimeError):m.settings_from_container(c)

    def test_multiple_networks_fail(self):
        c=container();c['NetworkSettings']['Networks']['unexpected']={}
        with self.assertRaises(RuntimeError):m.settings_from_container(c)

    def test_nonstandard_binding_is_not_silently_changed(self):
        c=container();c['HostConfig']['PortBindings']['8000/tcp'][0]['HostIp']='127.0.0.1'
        with self.assertRaises(RuntimeError):m.settings_from_container(c)

    def test_new_managed_container_is_adopted_once(self):
        c=container();healthy=copy.deepcopy(c)
        healthy['Config']['Labels']={'com.docker.compose.project':m.PROJECT}
        events=[]; settings=m.settings_from_container(c)
        def inspect(name=m.APP):
            return None if name==m.BACKUP else healthy if any('up' in e for e in events) else c
        def run(args,**kw):events.append(args)
        with patch.object(m,'inspect',side_effect=inspect),patch.object(m,'load_settings',return_value=settings),patch.object(m,'run',side_effect=run):
            m.main(['up'])
        up=next(e for e in events if 'up' in e)
        self.assertIn('--no-deps',up);self.assertIn('--no-build',up)
        self.assertIn('--wait',up)
        self.assertEqual(sum(e[0]=='rename' for e in events),1)
        self.assertFalse(any(e[0] in ('volume','down') for e in events))

    def test_managed_up_does_not_stop_or_rename(self):
        c=container();c['Config']['Labels']={'com.docker.compose.project':m.PROJECT}
        events=[]
        with patch.object(m,'inspect',return_value=c),patch.object(m,'load_settings',return_value=m.settings_from_container(c)),patch.object(m,'run',side_effect=lambda args,**kw:events.append(args)):
            m.main(['up'])
        self.assertFalse(any(e[0] in ('stop','rename') for e in events))

    def test_failed_adoption_restores_backup(self):
        c=container()
        def inspect(name=m.APP):return None if name==m.BACKUP else c
        def run(args,**kw):
            if 'up' in args:raise RuntimeError('synthetic subprocess error')
        with patch.object(m,'inspect',side_effect=inspect),patch.object(m,'load_settings',return_value=m.settings_from_container(c)),patch.object(m,'run',side_effect=run),patch.object(m,'restore_backup') as restore:
            with self.assertRaises(RuntimeError):m.main(['up'])
            restore.assert_called_once()

    def test_rollback_never_removes_volumes(self):
        events=[]
        with patch.object(m,'inspect',return_value=container()),patch.object(m,'run',side_effect=lambda args,**kw:events.append(args)):
            m.restore_backup()
        self.assertIn(['rm',m.APP],events)
        self.assertFalse(any('-v' in e or 'volume' in e for e in events))

    def test_canonical_application_is_mcp_only_and_external_storage(self):
        import yaml
        config=yaml.safe_load(m.COMPOSE_FILE.read_text(encoding='utf-8'))
        self.assertEqual(set(config['services']),{'echomind'})
        app=config['services']['echomind']
        self.assertEqual((m.COMPOSE_FILE.parent / app['build']['context']).resolve(),m.ROOT)
        self.assertTrue((m.ROOT / app['build']['dockerfile']).is_file())
        self.assertNotIn('env_file',app);self.assertNotIn('depends_on',app)
        self.assertEqual(app['environment']['ECHOMIND_KNOWLEDGE_BACKEND'],'mcp-stdio')
        self.assertTrue(config['networks']['echomind-network']['external'])
        self.assertTrue(next(v for v in app['volumes'] if v['target']=='/app/skills')['read_only'])
        self.assertTrue(all(not v['bind']['create_host_path'] for v in app['volumes']))


if __name__=='__main__':unittest.main()
