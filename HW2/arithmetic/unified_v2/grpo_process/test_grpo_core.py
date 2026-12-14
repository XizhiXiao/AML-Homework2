import unittest
import torch
from grpo_core import group_advantages,loss_terms

class GRPOTests(unittest.TestCase):
    def test_group_normalization_and_constant_groups(self):
        rewards=torch.tensor([0.,0.,0.,0.,1.,1.,1.,1.,0.,0.,0.,1.])
        a=group_advantages(rewards,4).reshape(-1,4)
        self.assertTrue(torch.equal(a[:2],torch.zeros_like(a[:2])))
        torch.testing.assert_close(a[2].mean(),torch.tensor(0.),atol=1e-6,rtol=0)
        self.assertGreater(a[2,-1],0);self.assertTrue(bool((a[2,:3]<0).all()))
        self.assertTrue(bool(torch.isfinite(a).all()))
    def test_clipping_blocks_favorable_out_of_range_gradients(self):
        new=torch.tensor([[1.5,.5]]).log().requires_grad_()
        old=torch.zeros_like(new)
        # Positive advantage must clip ratio>1.2; negative must clip ratio<0.8.
        for advantage,pos in [(1.,0),(-1.,1)]:
            z=new.detach().clone().requires_grad_()
            terms=loss_terms(z,old,z.detach(),torch.ones_like(z,dtype=torch.bool),torch.tensor([advantage]),beta=0)
            terms['loss'].backward()
            self.assertEqual(z.grad[0,pos].item(),0.)
            self.assertNotEqual(z.grad[0,1-pos].item(),0.)
    def test_sequence_mean_padding_and_detached_rollout(self):
        z=torch.zeros(2,3,requires_grad=True)
        old=torch.zeros(2,3,requires_grad=True);ref=torch.zeros(2,3,requires_grad=True)
        mask=torch.tensor([[True,False,False],[True,True,True]])
        t=loss_terms(z,old,ref,mask,torch.tensor([1.,1.]),beta=0)
        torch.testing.assert_close(t['loss'],torch.tensor(-2.))
        t['loss'].backward()
        self.assertEqual(z.grad[0,1].item(),0)
        torch.testing.assert_close(z.grad[0].sum(),z.grad[1].sum())
        self.assertIsNone(old.grad);self.assertIsNone(ref.grad)
    def test_zero_reward_has_no_actor_gradient_and_kl_pulls_to_reference(self):
        z=torch.tensor([[-1.]],requires_grad=True)
        t=loss_terms(z,z.detach(),torch.tensor([[-2.]]),torch.ones_like(z,dtype=torch.bool),torch.tensor([0.]))
        t['actor'].backward(retain_graph=True);self.assertEqual(z.grad.item(),0)
        t['loss'].backward();self.assertGreater(z.grad.item(),0)
        self.assertGreater(t['sampled_kl'].item(),0)

if __name__=='__main__':unittest.main()
