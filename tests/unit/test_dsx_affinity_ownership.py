import unittest
from unittest.mock import Mock
import psutil
from mm_infer.maintenance.dsx_affinity import owned_workers


class AffinityOwnershipTests(unittest.TestCase):
    def test_only_proven_descendants_survive_launcher_exit(self):
        worker = Mock(pid=17)
        worker.cmdline.return_value = ['/loader', '/owned/dsx']
        worker.is_running.return_value = True
        unrelated = Mock(pid=18)
        unrelated.cmdline.return_value = ['/other/worker']
        owner = Mock()
        owner.children.return_value = [worker, unrelated]
        tracked = {}
        self.assertEqual(owned_workers(owner, tracked, '/owned/dsx'), [worker])
        owner.children.side_effect = psutil.NoSuchProcess(1)
        self.assertEqual(owned_workers(owner, tracked, '/owned/dsx'), [worker])
        worker.is_running.return_value = False
        self.assertEqual(owned_workers(owner, tracked, '/owned/dsx'), [])
