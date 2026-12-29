"""Online hard cap on processed second-stage PCM samples, no future scores."""
class SampleBucket:
    def __init__(self,window_samples,num=35,den=100,burst=1):
        if not isinstance(window_samples,int)or window_samples<=0 or not 0<=num<=den or den<=0 or burst<1:raise ValueError("invalid budget")
        self.window=window_samples;self.num=num;self.den=den;self.cap=window_samples*den*burst;self.credit=0;self.ticks=0;self.spent=0
    def step(self,eligible,cost):
        if not 0<cost<=self.window:raise ValueError("invalid cost")
        self.ticks+=1;self.credit=min(self.cap,self.credit+self.window*self.num)
        if eligible and self.credit>=cost*self.den:
            self.credit-=cost*self.den;self.spent+=cost
            return True
        return False
