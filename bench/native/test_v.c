#include <stdio.h>
extern int vk_init(void); extern int vk_add(float*,float*,float*,int);
int main(){ int r=vk_init(); printf("init=%d\n",r); if(r)return 1;
 float a[64],b[64],c[64]; for(int i=0;i<64;i++){a[i]=i;b[i]=2*i;}
 int s=vk_add(a,b,c,64); printf("add=%d c0=%f\n",s,c[0]); return 0; }
